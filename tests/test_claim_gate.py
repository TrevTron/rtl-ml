from experiments.qex_v3.claim_gate import audit_text


def test_claim_gate_rejects_disproven_affirmations():
    assert "v2_as_modulation_accuracy" in audit_text("We achieved 96.875% modulation recognition accuracy.")
    assert "universal_noise_affirmation" in audit_text("145 MHz is a universal noise class.")
    assert "conditional_as_overall" in audit_text("Overall accuracy was 76.634%.")
    assert "v1_absolute_no_signal" in audit_text("Not a single one contained a real signal.")
    assert "blanket_v4_driver_claim" in audit_text("The stock driver does not support the R828D.")
    assert "v4_fixed_price" in audit_text("I used the RTL-SDR Blog V4 ($40).")
    assert "marginal_bound_as_domain_detector" in audit_text(
        "The 3-sigma check proved every sample was outside the training domain."
    )


def test_claim_gate_allows_scoped_language():
    text = (
        "V2 achieved 96.875% within one service-context campaign. "
        "145 MHz is not a universal noise class. "
        "The 76.634% result applies only at SNR >= 10 dB. "
        "The highest observed exploratory all-SNR score was 48.953%. "
        "Every live observation crossed at least one marginal 3-sigma feature bound."
    )
    assert audit_text(text) == []
