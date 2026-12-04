import pytest

from optics_framework.common import utils
from optics_framework.common.agent_core import Action, Fail, Recorder, RecorderNote, prepare
from optics_framework.common.screen_snapshot import RefTable, ladder, recordable_present
from tests.units.fakes import Node, Phone, phone_keywords


def _native(label: str, cls: str, act: list[str], rid: str = "", y: int = 0) -> dict:
    extra = {"class": cls, "resource-id": rid} if rid else {"class": cls}
    entry = {"text": label, "bounds": [0, y, 100, y + 20], "act": act, "extra": extra}
    return entry | {"loc": f'//{cls}[@id="{rid}"]'} if rid and ":" not in rid else entry


def _read(*texts: str, shift: int = 0) -> list[dict]:
    return [
        {"text": text, "bounds": {"x1": shift, "y1": 40 * i + shift, "x2": 100 + shift, "y2": 40 * i + 30 + shift},
         "act": ["tap"], "extra": {"class": "Text"}, "ocr": True, "ocr_index": texts[:i].count(text)}
        for i, text in enumerate(texts)
    ]


def _calculator(display: str) -> list[dict]:
    return [_native(display, "static_text", []), _native("7", "button", ["tap"], rid="Seven", y=20),
            _native("", "button", ["tap"], rid="Equals", y=40)]


def _note(text: str, rid: str = "") -> list[dict]:
    return [_native("File menu", "menu_item", ["tap"]), _native(text, "text_area", ["tap", "input"], rid=rid, y=20)]


def _editor(title: str) -> list[dict]:
    return [_native(title, "window", ["tap"]), _native("File menu", "menu_item", ["tap"], y=20),
            _native("Edit menu", "menu_item", ["tap"], y=40)]


@pytest.mark.parametrize(("before", "after"), [
    (_calculator("0"), _calculator("17×23")),
    (_note(""), _note("Hello optics")),
    (_note("", rid="First Text View"), _note("Hello optics", rid="First Text View")),
    (_editor("Untitled 1 - Mousepad"), _editor("*Untitled 1 - Mousepad")),
], ids=["own_id_under_a_changing_display", "field_gets_text", "field_with_id_gets_text", "window_title_changes"])
def test_controls_keep_their_refs_when_text_on_the_screen_changes(before, after):
    refs = RefTable()
    first = [row.ref for row in refs.snapshot(before).rows]

    assert [row.ref for row in refs.snapshot(after).rows][1:] == first[1:]


def test_ocr_rows_keep_refs_and_text_when_a_camera_frame_moves_and_reads_punctuation_differently():
    refs = RefTable()
    first = refs.snapshot(_read("8.57", "Picture in Picture", "AirDrop and more:"))

    moved = refs.snapshot(_read("8:57", "picture in Picture", "AirDrop and more.", shift=3))

    assert [(r.ref, r.label) for r in moved.rows] == [(r.ref, r.label) for r in first.rows]


def test_an_ocr_row_shows_its_new_text_when_the_text_changes():
    refs = RefTable()
    refs.snapshot(_read("4.2", "+"))

    now = refs.snapshot(_read("42", "="))

    assert [r.label for r in now.rows] == ["42", "="]
    assert len({r.ref for r in now.all_rows} | {r.ref for r in refs.snapshot(_read("+")).all_rows}) == 3


def test_typing_targets_a_camera_read_label_but_not_a_known_label():
    def enter_text(element, text):
        return None

    refs = RefTable()
    search = refs.snapshot(_read("Search", "Wi-Fi")).rows[0]
    calls = prepare(Action("type", target=search.ref, text="wallpaper"), refs, {"enter_text": enter_text}).calls
    assert [(c.keyword, c.params["text"]) for c in calls] == [("enter_text", "wallpaper")]

    label = refs.snapshot([_native("Search", "static_text", [])]).rows[0]
    action = Action("type", target=label.ref, text="wallpaper")
    with pytest.raises(Fail, match="not a text field"):
        prepare(action, refs, {"enter_text": enter_text})


def test_a_recording_of_camera_taps_names_glyphs_and_flags_text_that_holds_a_number():
    def press_element(element, repeat="1", offset_x="0", offset_y="0", index="0"):
        return None

    keywords = {"press_element": press_element}
    refs = RefTable()
    recorder = Recorder(keywords)
    for n, row in enumerate(refs.snapshot(_read("<", "=", "See all 10539 properties", "3 BHK")).rows):
        recorder.add(n, prepare(Action("tap", target=row.ref), refs, keywords))

    _, elements = recorder.csv()
    assert [line.split(",")[0] for line in elements.splitlines()[1:]] == [
        "back_text", "menu_text", "see_all_properties_text", "bhk_text"]
    assert [note.split()[0] for note in recorder.notes] == ["see_all_properties_text", "bhk_text"]
    assert [note.kind for note in recorder.structured_notes] == ["number", "number"]


def test_a_label_names_the_open_menu_item_before_list_cells_with_the_same_text():
    refs = RefTable()
    refs.snapshot([_native("Playlist", "table_cell", ["tap"], y=0), _native("Playlist", "table_cell", ["tap"], y=20),
                   _native("Playlist", "menu_item", ["tap"], y=40)])

    assert refs.resolve("Playlist").cls == "menu_item"


def test_join_and_split_locators_round_trips_backslashes_and_pipes():
    items = [
        "C:\\",
        "Pay | $50",
        r"C:\a\|b",
        "Receipt",
        '//*[@text="Tom | Jerry"]',
        "css=div[data-x='a|b']",
    ]
    joined = utils.join_locators(items)
    assert utils.split_locators(joined) == items


@pytest.mark.parametrize("strict", [False, True])
def test_pipe_label_stays_pure_text_rung_for_ocr_and_tree_rows(strict):
    label = "Pay | $50"
    ocr_snap = RefTable().snapshot(_read(label, "Confirm"))
    ocr_row = ocr_snap.row("e1")
    assert ocr_row is not None
    assert ladder(ocr_row, ocr_snap).replay == label
    assert recordable_present([label, "e1"], ocr_snap, strict=strict) == ([label, label], [])

    tree_snap = RefTable().snapshot([_native(label, "StaticText", [])])
    assert recordable_present([label], tree_snap, strict=strict) == ([label], [])


def test_partial_tree_row_prefers_replayable_locator_over_plain_text():
    row_with_loc = _native("Purchase Complete – Order #4821", "StaticText", [], rid="order_done")
    row_no_loc = {"text": "Purchase Complete – Subtitle", "bounds": [0, 30, 100, 50], "act": [], "extra": {"class": "StaticText"}}

    snap_with_loc = RefTable().snapshot([row_with_loc])
    assert recordable_present(["Purchase Complete"], snap_with_loc, strict=False) == (
        ['//StaticText[@id="order_done"]'], [],
    )
    assert recordable_present(["Purchase Complete"], snap_with_loc, strict=True)[0] == []

    snap_no_loc = RefTable().snapshot([row_no_loc])
    assert recordable_present(["Purchase Complete"], snap_no_loc, strict=False) == (
        ["Purchase Complete"], [],
    )


def test_ocr_pipe_label_stays_single_target_through_split_locators_and_replay(tmp_path):
    def press_element(element, repeat="1", offset_x="0", offset_y="0", index="0"):
        return None

    def assert_presence(elements, timeout_str="30", rule="any", event_name=None, fail=True):
        return True

    label = "Pay | $50"
    snap = RefTable().snapshot(_read(label, "Confirm"))
    recorder = Recorder({"press_element": press_element, "assert_presence": assert_presence})

    recorder.add_check(1, [label, "Confirm"], [], snap)
    elements_arg = recorder.steps[0][1][0]
    split = utils.split_locators(elements_arg)
    assert split == [label, "Confirm"]
    assert all(utils.determine_element_type(part) == "Text" for part in split)

    replay_ok = phone_keywords(
        Phone([Node(label, (10, 20), ocr=True), Node("Confirm", (10, 50), ocr=True)]),
        tmp_path, ocr=True, camera=True,
    ).verifier
    assert replay_ok.assert_presence(elements_arg, "0", rule="all") is True

    replay_split = phone_keywords(
        Phone([Node("Pay", (10, 20), ocr=True), Node("Confirm", (10, 50), ocr=True), Node("$50", (10, 80), ocr=True)]),
        tmp_path, ocr=True, camera=True,
    ).verifier
    assert replay_split.assert_presence(elements_arg, "0", rule="all", fail="false") is False

    # Trailing backslash + literal pipe in separate items must round-trip cleanly too.
    bs_snap = RefTable().snapshot(_read("C:\\", "Receipt"))
    bs_recorder = Recorder({"press_element": press_element, "assert_presence": assert_presence})
    bs_recorder.add_check(1, ["C:\\", "Receipt"], [], bs_snap)
    assert utils.split_locators(bs_recorder.steps[0][1][0]) == ["C:\\", "Receipt"]
    assert RecorderNote("check_not_recorded", "x") not in bs_recorder.structured_notes
