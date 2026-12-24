import pytest

from finetune.config import DatasetSpec
from finetune.data.license import LicenseError, check_licenses


def spec(lic, name="d"):
    return DatasetSpec(name=name, hf_id=f"o/{name}", split="train", license=lic, format="instruction")


def test_allowed_variants_pass():
    specs = [spec("MIT", "a"), spec(" apache-2.0 ", "b"), spec("ODC-By", "c")]
    cards = {"o/a": "mit", "o/b": "apache-2.0", "o/c": "odc-by"}
    check_licenses(specs, cards.get)


def test_disallowed_license_stops():
    with pytest.raises(LicenseError, match="cc-by-nc-4.0"):
        check_licenses([spec("cc-by-nc-4.0")], lambda _: "cc-by-nc-4.0")


def test_card_mismatch_stops():
    with pytest.raises(LicenseError) as e:
        check_licenses([spec("mit")], lambda _: "gpl-3.0")
    assert "mit" in str(e.value) and "gpl-3.0" in str(e.value)


def test_card_without_license_stops():
    with pytest.raises(LicenseError):
        check_licenses([spec("mit")], lambda _: None)


def test_multi_license_card_all_must_be_allowed():
    with pytest.raises(LicenseError, match="cc-by-nc-4.0"):
        check_licenses([spec("mit")], lambda _: ["mit", "cc-by-nc-4.0"])


def test_multi_license_card_allowed():
    check_licenses([spec("mit")], lambda _: ["MIT", "apache-2.0"])


def test_declared_must_be_on_card_list():
    with pytest.raises(LicenseError):
        check_licenses([spec("mit")], lambda _: ["apache-2.0"])
