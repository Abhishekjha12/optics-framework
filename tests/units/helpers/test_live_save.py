import csv
import os
from types import SimpleNamespace

import pytest

from optics_framework.common.agent_core import Focus, RecorderNote
from optics_framework.common.base_factory import InstanceFallback
from optics_framework.common.config_handler import Config, NLAgentConfig
from optics_framework.common.error import Code, OpticsError
from optics_framework.common.models import ElementData
from optics_framework.common.step_curation import CURATION_SCHEMA
from optics_framework.helper import live_tui
from optics_framework.helper.live import LiveController, NLRunStatus, SaveConflictError


class _Controller(LiveController):
    def __init__(self, folder: str, elements: ElementData | None = None):
        self.folder_path = folder
        self._artifacts_dir = os.path.join(folder, "no_artifacts")  # absent -> no snapshot
        self.config = Config()
        self.recorded = []
        self.saved = False
        # save() merges these into the project's tracked elements CSV; the flag
        # short-circuits ensure_elements_loaded's own project walk.
        self._elements_loaded = True
        self._agent_elements = set()
        self._secret_names = set()
        self._nl_notes = []
        self._focus = Focus()
        self._nl_agent = None
        self._action_keyword = SimpleNamespace(ai_self_heal_enabled=False)
        self.session = SimpleNamespace(elements=elements if elements is not None else ElementData())


@pytest.fixture
def c(tmp_path):
    return _Controller(str(tmp_path))


def _rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_duplicate_test_case_name_raises_conflict(c):
    c.recorded = [("launch_app", [])]
    c.save("Shared TC", "mod_a")

    c.recorded = [("scroll", [])]
    with pytest.raises(SaveConflictError) as exc:
        c.save("Shared TC", "mod_b")
    assert ("test case", "Shared TC") in exc.value.conflicts


@pytest.mark.parametrize(
    "test_case,module,message",
    [("!!!", "mod", "Invalid test case"), ("TC", "@@@", "Invalid module")],
)
def test_invalid_names_are_refused(c, test_case, module, message):
    c.recorded = [("launch_app", [])]
    with pytest.raises(OpticsError) as exc:
        c.save(test_case, module)
    assert exc.value.code == Code.E0501
    assert message in str(exc.value)


def _seed_elements_csv(tmp_path, content: str) -> str:
    """Create the scaffold-convention ``test_data/elements.csv``; returns its path."""
    elements_dir = tmp_path / "test_data"
    elements_dir.mkdir()
    elements_path = elements_dir / "elements.csv"
    elements_path.write_text(content, encoding="utf-8")
    return str(elements_path)


def test_resave_appends_no_duplicate_element_rows(tmp_path):
    elements_path = _seed_elements_csv(tmp_path, "Element_Name,Element_ID\nHeading,//h1\n")
    c = _Controller(str(tmp_path), ElementData(elements={
        "Heading": ["//h1"],
        "Submit_Button": ["//button[@type='submit']"],
    }))
    c.recorded = [("launch_app", [])]
    first = c.save("TC", "mod")

    c.recorded = [("scroll", [])]
    second = c.save("TC", "mod", allow_append=True)  # same module -> conflict path opted in

    assert second.elements_path == first.elements_path == elements_path
    assert _rows(second.elements_path) == [
        {"Element_Name": "Heading", "Element_ID": "//h1"},
        {"Element_Name": "Submit_Button", "Element_ID": "//button[@type='submit']"},
    ]


class _ScriptedLLM:
    def __init__(self, replies):
        self._replies = list(replies)

    def generate_json(self, _prompt, response_schema, images=None, system=None, temperature=None):
        if response_schema is CURATION_SCHEMA:
            return {"keep": [], "reason": "keep all"}
        return self._replies.pop(0)


class ActionKeyword:
    def __init__(self, rows, after_label="Saved"):
        self._rows = rows
        self._after_label = after_label

    def press_element(self, element, repeat="1", offset_x="0", offset_y="0", index="0"):
        self._rows[0].append(
            {"text": self._after_label, "act": [], "bounds": [0, 30, 80, 50], "extra": {"class": "StaticText"}}
        )
        return element


class Verifier:
    def assert_presence(self, elements, timeout_str="30", rule="any", event_name=None, fail=True):
        return True


def _nl_save_controller(tmp_path, config, replies, after_label="Saved"):
    rows = [[{"text": "Go", "act": ["tap"], "bounds": [0, 0, 50, 20], "loc": '//button[@id="go"]', "extra": {"class": "Button"}}]]

    ctrl = _Controller(str(tmp_path))
    ctrl.config = config
    ctrl.keyword_map = {
        "press_element": ActionKeyword(rows, after_label).press_element,
        "assert_presence": Verifier().assert_presence,
    }
    ctrl.session.optics = SimpleNamespace(get_llm=lambda: InstanceFallback([_ScriptedLLM(replies)]))
    ctrl.screenshot_png_bytes = lambda: b"\x89PNG\r\n\x1a\n"
    ctrl.screen_elements = lambda _png: rows[0]
    ctrl.page_source = lambda: None
    return ctrl


@pytest.mark.parametrize(
    ("config", "expected_steps", "expected_has_assert"),
    [
        (Config(), [("Press Element", "${go_button}", "")], False),
        (Config(nl_agent=NLAgentConfig(assert_on_done=False)), [("Press Element", "${go_button}", "")], False),
        (
            Config(nl_agent=NLAgentConfig(assert_on_done=True)),
            [("Press Element", "${go_button}", ""), ("Assert Presence", "Saved", "rule=all")],
            True,
        ),
    ],
    ids=["default_opt_in_false", "explicitly_disabled", "explicitly_enabled"],
)
def test_nl_run_save_appends_assert_presence_according_to_config(
    tmp_path, fake_time, config, expected_steps, expected_has_assert,
):
    replies = [
        {"last_step": "none", "thought": "Tap Go", "action": "tap", "target": "e1", "expect_present": ["Saved"]},
        {"last_step": "pass", "thought": "Done", "action": "done", "expect_present": ["Saved"]},
    ]
    ctrl = _nl_save_controller(tmp_path, config, replies)

    summary = ctrl.run_natural_language("Tap Go until Saved", on_step=lambda _s: None)
    saved = ctrl.save("Checkout", "OpenSaved")

    assert summary.status is NLRunStatus.PASS
    module_rows = [(r["module_step"], r.get("param_1", ""), r.get("param_2", "")) for r in _rows(saved.modules_path)]
    assert module_rows == expected_steps
    assert saved.has_assert is expected_has_assert
    assert saved.notes == []


class _FakeApp:
    def invalidate(self):
        pass


@pytest.mark.usefixtures("pt_app_session")
def test_nl_save_warns_when_no_check_recorded_and_clears_notes(tmp_path, fake_time, monkeypatch):
    replies = [
        {"last_step": "none", "thought": "Tap Go", "action": "tap", "target": "e1"},
        {"last_step": "pass", "thought": "Done", "action": "done", "expect_present": ["Purchase Complete"]},
    ]
    ctrl = _nl_save_controller(
        tmp_path,
        Config(strict_element_match=True, nl_agent=NLAgentConfig(assert_on_done=True)),
        replies,
        after_label="Purchase Complete – Order #4821",
    )
    summary = ctrl.run_natural_language("Tap Go until Purchase Complete", on_step=lambda _s: None)
    assert summary.status is NLRunStatus.PASS

    tui = live_tui.LiveTUI(ctrl)
    monkeypatch.setattr(live_tui, "get_app", lambda: _FakeApp())
    tui._cmd_save("Checkout OpenFlow")

    assert any(
        "⚠ No success check was added:" in e.raw
        and "Purchase Complete" in e.raw
        and "Add an Assert Presence step by hand." in e.raw
        for e in tui.entries
    )

    ctrl.recorded = [("Press Element", ["${go_button}"])]
    second = ctrl.save("Checkout2", "SecondFlow")
    assert second.notes == []


@pytest.mark.usefixtures("pt_app_session")
def test_save_derives_has_assert_across_mixed_manual_and_nl_steps(tmp_path, fake_time, monkeypatch):
    # Case 1: manual Assert Presence before an unverified NL run sets has_assert=True, avoiding false missing-check wording.
    replies = [
        {"last_step": "pass", "thought": "Done", "action": "done"},
        {"last_step": "pass", "thought": "Done", "action": "done"},
    ]
    ctrl = _nl_save_controller(
        tmp_path,
        Config(nl_agent=NLAgentConfig(assert_on_done=True)),
        replies,
    )
    ctrl.recorded = [("Assert Presence", ["Header", "rule=any"])]
    summary = ctrl.run_natural_language("Confirm ready", on_step=lambda _s: None)
    assert summary.status is NLRunStatus.UNVERIFIED

    tui = live_tui.LiveTUI(ctrl)
    monkeypatch.setattr(live_tui, "get_app", lambda: _FakeApp())
    tui._cmd_save("Mixed ManualThenNL")

    warnings = [e.raw for e in tui.entries if e.raw.startswith("⚠")]
    assert len(warnings) == 1
    assert "No success check was added" not in warnings[0]
    assert "no expectations" in warnings[0]

    # Case 2: even with has_assert=False (e.g. opt-in assert_on_done disabled), non-check notes do not claim missing check.
    ctrl2 = _Controller(str(tmp_path / "case2"))
    os.makedirs(ctrl2.folder_path, exist_ok=True)
    ctrl2.recorded = [("Press Element", ["${go_button}"])]
    ctrl2._nl_notes = [
        RecorderNote("secret", "replace <redacted> for pin_value before running: write it as @:value"),
        RecorderNote("number", "order_text holds the number 42: keep only the words around it"),
    ]
    tui2 = live_tui.LiveTUI(ctrl2)
    tui2._cmd_save("Auth LoginPin")

    warnings2 = [e.raw for e in tui2.entries if e.raw.startswith("⚠")]
    assert len(warnings2) == 2
    assert all("No success check was added" not in w for w in warnings2)
    assert "<redacted>" in warnings2[0]
    assert "42" in warnings2[1]
