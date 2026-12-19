"""Tests for per-persona voice profiles (APEX2-094)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import persona_voices as pv  # noqa: E402

VOICES = ["en-narrator", "en-bright", "en-deep"]


def test_make_profile_happy_path():
    p = pv.make_profile("en-bright", VOICES, pitch_st=2.0, rate=1.25)
    assert p.voice_id == "en-bright"
    assert p.pitch_st == 2.0
    assert p.rate == 1.25


def test_make_profile_defaults_neutral():
    p = pv.make_profile("en-deep", VOICES)
    assert p.pitch_st == 0.0
    assert p.rate == 1.0


def test_unknown_voice_rejected():
    with pytest.raises(pv.VoiceError, match="unknown voice"):
        pv.make_profile("en-ghost", VOICES)


def test_non_string_voice_rejected():
    with pytest.raises(pv.VoiceError):
        pv.make_profile(None, VOICES)


@pytest.mark.parametrize("pitch", [-12.5, 12.5, float("nan")])
def test_pitch_out_of_range_rejected(pitch):
    with pytest.raises(pv.VoiceError, match="pitch_st"):
        pv.make_profile("en-narrator", VOICES, pitch_st=pitch)


@pytest.mark.parametrize("pitch", [-12.0, 12.0])
def test_pitch_boundaries_accepted(pitch):
    assert pv.make_profile("en-narrator", VOICES, pitch_st=pitch).pitch_st == pitch


@pytest.mark.parametrize("rate", [0.49, 2.01])
def test_rate_out_of_range_rejected(rate):
    with pytest.raises(pv.VoiceError, match="rate"):
        pv.make_profile("en-narrator", VOICES, rate=rate)


def test_rate_boundaries_accepted():
    assert pv.make_profile("en-narrator", VOICES, rate=0.5).rate == 0.5
    assert pv.make_profile("en-narrator", VOICES, rate=2.0).rate == 2.0


def test_bool_is_not_a_number():
    with pytest.raises(pv.VoiceError):
        pv.make_profile("en-narrator", VOICES, rate=True)


def test_string_number_rejected():
    with pytest.raises(pv.VoiceError):
        pv.make_profile("en-narrator", VOICES, pitch_st="2")


def test_registry_needs_voices():
    with pytest.raises(pv.VoiceError):
        pv.VoiceRegistry([])


def test_registry_default_must_be_available():
    with pytest.raises(pv.VoiceError):
        pv.VoiceRegistry(VOICES, default=pv.VoiceProfile("en-ghost"))


def test_registry_default_voice_is_first_available():
    reg = pv.VoiceRegistry(VOICES)
    assert reg.profile_for("anyone").voice_id == "en-narrator"


def test_registry_dedupes_available_voices():
    reg = pv.VoiceRegistry(["a", "a", "b"])
    assert reg.available == ("a", "b")


def test_assign_then_lookup():
    reg = pv.VoiceRegistry(VOICES)
    reg.assign("Ada", "en-bright", pitch_st=1.0, rate=1.1)
    p = reg.profile_for("Ada")
    assert p.voice_id == "en-bright"
    assert p.rate == 1.1


def test_each_persona_keeps_its_own_profile():
    reg = pv.VoiceRegistry(VOICES)
    reg.assign("Ada", "en-bright")
    reg.assign("Bo", "en-deep")
    assert reg.profile_for("Ada").voice_id == "en-bright"
    assert reg.profile_for("Bo").voice_id == "en-deep"


def test_assign_rejects_blank_persona():
    reg = pv.VoiceRegistry(VOICES)
    with pytest.raises(pv.VoiceError):
        reg.assign("   ", "en-bright")


def test_assign_rejects_bad_voice_and_keeps_previous():
    reg = pv.VoiceRegistry(VOICES)
    reg.assign("Ada", "en-bright")
    with pytest.raises(pv.VoiceError):
        reg.assign("Ada", "en-ghost")
    assert reg.profile_for("Ada").voice_id == "en-bright"


def test_unassign_reverts_to_default():
    reg = pv.VoiceRegistry(VOICES)
    reg.assign("Ada", "en-deep")
    assert reg.unassign("Ada") is True
    assert reg.profile_for("Ada").voice_id == "en-narrator"


def test_unassign_missing_returns_false():
    reg = pv.VoiceRegistry(VOICES)
    assert reg.unassign("nobody") is False


def test_personas_sorted():
    reg = pv.VoiceRegistry(VOICES)
    reg.assign("Zed", "en-deep")
    reg.assign("Ada", "en-bright")
    assert reg.personas() == ["Ada", "Zed"]


def test_export_round_trips_through_load():
    src = pv.VoiceRegistry(VOICES)
    src.assign("Ada", "en-bright", pitch_st=-3.0, rate=0.8)
    dumped = src.export()
    dst = pv.VoiceRegistry(VOICES)
    assert dst.load(dumped) == []
    assert dst.profile_for("Ada") == src.profile_for("Ada")


def test_load_skips_invalid_entries_and_reports_them():
    reg = pv.VoiceRegistry(VOICES)
    rejected = reg.load({
        "Ada": {"voice_id": "en-bright", "pitch_st": 0, "rate": 1},
        "Bo": {"voice_id": "en-ghost"},
        "Cy": {"voice_id": "en-deep", "rate": 9},
        "Di": "not a mapping",
    })
    assert sorted(rejected) == ["Bo", "Cy", "Di"]
    assert reg.personas() == ["Ada"]


def test_load_does_not_wipe_existing_profiles():
    reg = pv.VoiceRegistry(VOICES)
    reg.assign("Keep", "en-deep")
    reg.load({"Ada": {"voice_id": "en-bright"}})
    assert reg.profile_for("Keep").voice_id == "en-deep"


def test_to_dict_has_expected_keys():
    p = pv.VoiceProfile("en-deep", 1.5, 0.75)
    assert p.to_dict() == {"voice_id": "en-deep", "pitch_st": 1.5, "rate": 0.75}


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-094-R2 PASS")
    raise SystemExit(code)
