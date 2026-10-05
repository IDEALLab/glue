import torch
import sys
import os

# Add project root to path
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from UAV.utils.set_seed import set_seed
from UAV.utils.dict_to_wandb import save_dict_to_wandb_artifact, load_dict_from_wandb_artifact
from UAV.opti_params import get_opti_case
from UAV.III_train_DF_coordination.coordination_model import CoordinationModel

# import models
from UAV.II_train_DD_coordination.sota_models.gan import DO_GAN, MDD_GAN, OT_GAN, do_gan_config, mdd_gan_config, ot_gan_config
from UAV.II_train_DD_coordination.sota_models.vae import VAE, simple_vae_config, cVAE, cvae_config
from UAV.II_train_DD_coordination.sota_models.diffusion import DiffusionModel, diff_config

def count_parameters(model):
    """Counts the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    device = torch.device("cpu")

    print("Calculating model parameters...")
    print("-" * 30)

    # DF Coordination Model
    coordination_model = CoordinationModel(zj_dim=4, device=device)
    coordination_model_params = count_parameters(coordination_model)
    print(f"DF Coordination Model: {coordination_model_params:,} parameters")
    print("-" * 30)


    # VAE Models
    print("VAE Models:")
    vae_model = VAE(device=device, config=simple_vae_config)
    
    # Count encoder and decoder separately for VAE
    encoder_modules = ['enc_placement', 'enc_latents', 'enc_cond', 'enc_merge', 'fc_mu', 'fc_logvar']
    decoder_modules = ['dec_shared', 'dec_input_skip', 'dec_placement', 'dec_latents']
    
    vae_encoder_params = sum(count_parameters(getattr(vae_model.basemodel, name)) 
                             for name in encoder_modules if hasattr(vae_model.basemodel, name))
    vae_decoder_params = sum(count_parameters(getattr(vae_model.basemodel, name)) 
                             for name in decoder_modules if hasattr(vae_model.basemodel, name))
    vae_total_params = count_parameters(vae_model.basemodel)
    
    print(f"  - VAE (simple):")
    print(f"    - Encoder: {vae_encoder_params:,} parameters")
    print(f"    - Decoder: {vae_decoder_params:,} parameters")
    print(f"    - Total: {vae_total_params:,} parameters")

    cvae_model = cVAE(device=device, config=cvae_config)
    # Count encoder and decoder separately for cVAE
    encoder_modules = ['enc_placement', 'enc_latents', 'enc_cond', 'enc_merge', 'fc_mu', 'fc_logvar']
    decoder_modules = ['dec_shared', 'dec_input_skip', 'dec_placement', 'dec_latents']
    
    cvae_encoder_params = sum(count_parameters(getattr(cvae_model.basemodel, name)) 
                              for name in encoder_modules if hasattr(cvae_model.basemodel, name))
    cvae_decoder_params = sum(count_parameters(getattr(cvae_model.basemodel, name)) 
                              for name in decoder_modules if hasattr(cvae_model.basemodel, name))
    cvae_total_params = count_parameters(cvae_model.basemodel)
    
    print(f"  - cVAE:")
    print(f"    - Encoder: {cvae_encoder_params:,} parameters")
    print(f"    - Decoder: {cvae_decoder_params:,} parameters")
    print(f"    - Total: {cvae_total_params:,} parameters")
    print("-" * 30)


    # GAN Models
    print("GAN Models:")
    # DO-GAN
    do_gan_model = DO_GAN(device=device, config=do_gan_config)
    do_gan_gen_params = count_parameters(do_gan_model.basemodel.generator)
    do_gan_disc_params = count_parameters(do_gan_model.basemodel.discriminator)
    print(f"  - DO-GAN:")
    print(f"    - Generator: {do_gan_gen_params:,} parameters")
    print(f"    - Discriminator: {do_gan_disc_params:,} parameters")
    print(f"    - Total: {do_gan_gen_params + do_gan_disc_params:,} parameters")

    # MDD-GAN
    mdd_gan_model = MDD_GAN(device=device, config=mdd_gan_config)
    mdd_gan_gen_params = count_parameters(mdd_gan_model.basemodel.generator)
    mdd_gan_disc_params = count_parameters(mdd_gan_model.basemodel.discriminator)
    print(f"  - MDD-GAN:")
    print(f"    - Generator: {mdd_gan_gen_params:,} parameters")
    print(f"    - Discriminator: {mdd_gan_disc_params:,} parameters")
    print(f"    - Total: {mdd_gan_gen_params + mdd_gan_disc_params:,} parameters")

    # OTC-GAN
    ot_gan_model = OT_GAN(device=device, config=ot_gan_config)
    ot_gan_gen_params = count_parameters(ot_gan_model.basemodel.generator)
    ot_gan_disc_params = count_parameters(ot_gan_model.basemodel.discriminator) # This is a classifier
    print(f"  - OTC-GAN:")
    print(f"    - Generator: {ot_gan_gen_params:,} parameters")
    print(f"    - Classifier: {ot_gan_disc_params:,} parameters")
    print(f"    - Total: {ot_gan_gen_params + ot_gan_disc_params:,} parameters")
    print("-" * 30)

    # Diffusion Model
    diffusion_model = DiffusionModel(device=device, config=diff_config)
    diffusion_params = count_parameters(diffusion_model.basemodel)
    diffusion_ema_params = sum(p.numel() for p in diffusion_model.ema_params)
    print(f"DiffusionModel:")
    print(f"  - Trainable: {diffusion_params:,} parameters")
    print(f"  - EMA (stored, not trainable): {diffusion_ema_params:,} parameters")
    print(f"  - Total memory footprint: {diffusion_params + diffusion_ema_params:,} parameters")
    print("-" * 30)


if __name__ == "__main__":
    main()

