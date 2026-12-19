"""APEX2-013 acceptance: Roleplay/Story/Engineering room presets instantiate real cast rooms."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.room_presets import (
    BUILTIN_PRESETS, RoomPreset, RoomPresetError, SeatSpec, get_preset,
    instantiate_preset, list_presets, load_preset, save_preset,
)


def _raises(fn):
    try:
        fn()
        raise AssertionError("expected RoomPresetError")
    except RoomPresetError:
        pass


def test_builtin_presets_registered_and_sized():
    assert set(BUILTIN_PRESETS) == {"roleplay", "story", "engineering"}
    assert get_preset("roleplay").label == "Roleplay"
    assert get_preset("engineering").cast_size == 4
    assert get_preset("engineering").max_speakers_per_turn == 4
    rows = {r["preset_id"]: r for r in list_presets()}
    assert rows["story"]["cast_size"] == 3
    _raises(lambda: get_preset("nope"))


def test_instantiate_seats_cast_with_prompts_and_topics():
    room = instantiate_preset(get_preset("roleplay"), room_name="Tavern Scene")
    assert room.name == "Tavern Scene"
    narrator = room._require("narrator")
    assert narrator.display_name == "Narrator"
    assert "Narrator" in narrator.system_prompt
    assert narrator.topics == ("scene", "setting", "description")
    assert narrator.metadata["preset"] == "roleplay"
    hero = room._require("hero")
    assert hero.role == "hero" and hero.display_name == "Hero"
    cast_ids = [p.persona_id for p in room._cast.values()]
    assert cast_ids == ["narrator", "hero", "trickster"]


def test_instantiate_engineering_reuses_catalog_roles():
    room = instantiate_preset(get_preset("engineering"))
    coder = room._require("coder")
    # seat prompt wins over the catalog default prompt (registered from preset)
    assert coder.system_prompt.startswith("You are the Coder")
    assert room._require("architect").priority_weight == 1.25


def test_display_overrides_and_counts():
    preset = RoomPreset(
        preset_id="duo", label="Duo", seats=[
            SeatSpec("lead", "Lead", "Lead the discussion.", topics=("plan",), count=2),
            SeatSpec("sidekick", "Sidekick", "Support the lead.", topics=("help",)),
        ], max_speakers_per_turn=9)
    assert preset.max_speakers_per_turn == 3  # clamped to cast size
    room = instantiate_preset(preset, display_overrides={"lead": "Captain"})
    assert room._require("captain").display_name == "Captain"
    assert room._require("lead_2").display_name == "Lead 2"
    assert room._require("sidekick").display_name == "Sidekick"


def test_clone_and_drop_roles():
    clone = get_preset("story").clone(preset_id="story_v2", label="Story V2",
                                      drop_roles=("editor",))
    assert clone.preset_id == "story_v2" and clone.cast_size == 2
    room = instantiate_preset(clone)
    assert "editor" not in room._cast


def test_validation():
    _raises(lambda: RoomPreset(preset_id="", label="X", seats=[
        SeatSpec("a", "A", "prompt")]))
    _raises(lambda: RoomPreset(preset_id="x", label="X", seats=[]))
    _raises(lambda: RoomPreset(preset_id="x", label="X", seats=[
        SeatSpec("a", "A", "prompt"), SeatSpec("a", "A2", "prompt")]))  # dup role
    _raises(lambda: SeatSpec.from_dict({"role": "a", "display_name": "A"}))  # no prompt
    _raises(lambda: SeatSpec.from_dict(
        {"role": "a", "display_name": "A", "system_prompt": "p", "count": 0}))


def test_json_roundtrip():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "preset.json"
        save_preset(get_preset("engineering"), path)
        loaded = load_preset(path)
        assert loaded.to_dict() == get_preset("engineering").to_dict()
        room = instantiate_preset(loaded)
        assert set(room._cast) == {"architect", "coder", "reviewer", "qa"}


def main():
    test_builtin_presets_registered_and_sized()
    test_instantiate_seats_cast_with_prompts_and_topics()
    test_instantiate_engineering_reuses_catalog_roles()
    test_display_overrides_and_counts()
    test_clone_and_drop_roles()
    test_validation()
    test_json_roundtrip()
    print("APEX2-013_OK: room presets instantiate validated cast rooms")


if __name__ == "__main__":
    main()
