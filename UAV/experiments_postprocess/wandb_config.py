"""W&B project/entity names."""

# experiment type -> W&B project name
PROJECT_MAP = {
    "alm_gd":      "I_ALM_GD",
    "bayesopt":    "I_TuRBO_iGD",
    "joint_model": "III_Data_Free",
    "do_gan":      "II_DO_GAN",
    "mdd_gan":     "II_MDD_GAN",
    "vae":         "II_VAE",
    "cvae":        "II_cVAE",
    "ot_gan":      "II_OT_GAN",
    "ddpm":        "II_DDPM",
}

# W&B project -> entity
PROJECT_ENTITY = {
    # glue-coordination
    "I_ALM_GD":          "glue-coordination",
    "I_TuRBO_iGD":       "glue-coordination",
    "III_Data_Free":      "glue-coordination",
    "II_DDPM":            "glue-coordination",
    "II_MDD_GAN":         "glue-coordination",
    "II_cVAE":            "glue-coordination",
    "II_OT_GAN":          "glue-coordination",
    "II_DO_GAN":          "glue-coordination",
    "II_VAE":             "glue-coordination",
    # taebersold-eth-zurich
    "JM Ablation Study":  "taebersold-eth-zurich",
}

DEFAULT_ENTITY = "glue-coordination"


def get_entity(project_name):
    """Resolve W&B entity for a given project name."""
    return PROJECT_ENTITY.get(project_name, DEFAULT_ENTITY)


def get_project(experiment_type):
    """Resolve W&B project name for a given experiment type."""
    return PROJECT_MAP.get(experiment_type)

