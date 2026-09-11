import numpy as np

from astro_lora_risk.interventions import (
    _component_key,
    _component_matched_control_exact,
    _exact_control_removal_fraction,
    _group_norm,
    _random_control_groups_exact,
)


def n(block, component):
    if component.startswith("mlp."):
        leaf = component.split(".")[1]
        return f"encoder.blocks.{block}.mlp.{leaf}"

    return (
        f"encoder.blocks.{block}."
        f"attention.{component}"
    )


def test_component_matched_control():
    target = [
        n(0, "kv_proj"),
        n(2, "kv_proj"),
        n(5, "q_proj"),
    ]

    names = []

    for block in range(6):
        for component in [
            "q_proj",
            "kv_proj",
            "out_proj",
        ]:
            names.append(
                n(block, component)
            )

    norms = {
        name: 1.0 + 0.02 * i
        for i, name in enumerate(names)
    }

    control = (
        _component_matched_control_exact(
            target,
            set(target),
            norms,
        )
    )

    assert len(control) == len(target)
    assert not (set(control) & set(target))

    assert sorted(
        _component_key(x)
        for x in control
    ) == sorted(
        _component_key(x)
        for x in target
    )

    assert (
        _group_norm(control, norms)
        + 1e-12
        >= _group_norm(target, norms)
    )


def test_exact_random_controls():
    target = [
        n(0, "q_proj"),
        n(1, "kv_proj"),
        n(2, "out_proj"),
    ]

    names = []

    for block in range(6):
        for component in [
            "q_proj",
            "kv_proj",
            "out_proj",
        ]:
            names.append(
                n(block, component)
            )

    norms = {
        name: 1.0 + 0.05 * i
        for i, name in enumerate(names)
    }

    rng = np.random.default_rng(91)

    groups = _random_control_groups_exact(
        target,
        set(target),
        norms,
        rng,
        count=10,
    )

    assert len(groups) == 10

    keys = {
        tuple(sorted(group))
        for group in groups
    }

    assert len(keys) == len(groups)

    target_norm = _group_norm(
        target,
        norms,
    )

    for group in groups:
        assert not (
            set(group) & set(target)
        )

        alpha = (
            _exact_control_removal_fraction(
                target,
                group,
                0.75,
                norms,
            )
        )

        assert 0 <= alpha <= 1

        removed_target = (
            0.75 * target_norm
        )

        removed_control = (
            alpha
            * _group_norm(
                group,
                norms,
            )
        )

        assert np.isclose(
            removed_target,
            removed_control,
        )
