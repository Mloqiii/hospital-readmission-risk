import pytest

from analysis import DIED_OR_HOSPICE, LABELS, diagnosis_group, load, prepare, run, split_by_patient


@pytest.fixture(scope="module")
def raw():
    return load()


@pytest.fixture(scope="module")
def results(raw):
    return run(raw)


@pytest.mark.parametrize("code, group", [
    ("428", "Heart and circulation"), ("250.83", "Diabetes"), ("486", "Breathing"),
    ("V57", "Other"), ("E909", "Other"), (float("nan"), "Other"), ("820", "Injury")])
def test_diagnosis_groups(code, group):
    assert diagnosis_group(code) == group


def test_no_patient_is_in_both_training_and_test(raw):
    df = prepare(raw)
    train, test = split_by_patient(df)
    assert not set(df["patient_nbr"].iloc[train]) & set(df["patient_nbr"].iloc[test])


def test_patients_who_died_are_left_out_and_race_and_gender_are_not_used(raw):
    assert not prepare(raw)["discharge_disposition_id"].isin(DIED_OR_HOSPICE).any()
    assert not {"race", "gender"} & set(LABELS)


def test_model_beats_random_calling(results):
    top20 = results["capacity"][19]
    assert top20["caught"] / results["test_readmitted"] > .33
    # An AUC far above published results on this data would suggest a leak
    assert all(.62 < m["test"] < .75 for m in results["models"])


def test_predicted_risks_match_reality(results):
    assert all(abs(c["expected"] - c["actual"]) < 3 for c in results["calibration"])


def test_calling_more_people_never_reaches_fewer(results):
    caught = [c["caught"] for c in results["capacity"]]
    assert caught == sorted(caught)
