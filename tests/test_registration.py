# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import easy.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    expected = {
        "Easy-Locomition-GO1": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "easy.tasks.locomition.config.go1.env_cfg:LocomitionEnvCfg",
            "default_agent": "rsl_rl",
        },
        "Easy-Locomition-GO1-DR": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "easy.tasks.locomition.config.go1.env_cfg_dr:LocomitionDREnvCfg",
            "default_agent": "rsl_rl",
        },
        "Easy-Locomition-GO1-Curriculum": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "easy.tasks.locomition.config.go1.env_cfg_curriculum:LocomitionCurriculumEnvCfg",
            "default_agent": "rsl_rl",
        },
        "Easy-Locomition-GO1-TS": {
            "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
            "env_cfg_entry_point": "easy.tasks.locomition.config.go1.env_cfg_ts:LocomitionTeacherStudentEnvCfg",
            "default_agent": "rsl_rl",
        },
    }

    for task_id, expected_values in expected.items():
        spec = gym.spec(task_id)
        assert spec.entry_point == expected_values["entry_point"]
        assert spec.kwargs["env_cfg_entry_point"] == expected_values["env_cfg_entry_point"]
        if "default_agent" in expected_values:
            assert spec.kwargs["default_agent"] == expected_values["default_agent"]

    # Stage 4 also registers the distillation agent configuration.
    ts_spec = gym.spec("Easy-Locomition-GO1-TS")
    assert (
        ts_spec.kwargs["rsl_rl_distillation_cfg_entry_point"]
        == "easy.tasks.locomition.config.go1.agents.rsl_rl_distillation_cfg:G1DistillationRunnerCfg"
    )


def test_g1_asset_uses_project_copy():
    """The G1 USD model should be loaded from the project-owned asset directory."""
    from easy.tasks.locomition.config.go1.env_cfg import G1_MINIMAL_USD_PATH, LocomitionEnvCfg

    assert G1_MINIMAL_USD_PATH.is_file(), f"missing project asset: {G1_MINIMAL_USD_PATH}"
    cfg = LocomitionEnvCfg()
    assert cfg.scene.robot.spawn.usd_path == str(G1_MINIMAL_USD_PATH)
