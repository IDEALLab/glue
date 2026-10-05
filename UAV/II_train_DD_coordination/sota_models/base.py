import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------------------------------------
#                               Common Blocks & Architecture Helpers
# ------------------------------------------------------------------------------------------------

class DeepMLPBlock(nn.Module):
    """
    Residual MLP block with skip connections every 6 layers.
    Matches the 'deep-mlp' architecture in UAV/III_train_DF_coordination/coordination_model.py
    """
    def __init__(self, input_dim, output_dim, hidden_dim, hidden_layers):
        super().__init__()
        
        # Create blocks with skip connections every 6 layers
        self.blocks = nn.ModuleList()
        num_blocks = (hidden_layers + 5) // 6  # Ceiling division
        
        for i in range(num_blocks):
            layers_in_block = min(6, hidden_layers - i * 6)
            if layers_in_block > 0:
                block_layers = []
                for _ in range(layers_in_block):
                    block_layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
                self.blocks.append(nn.Sequential(*block_layers))
        
        # Input projection to hidden_dim if needed, or just use input if dim matches
        if input_dim != hidden_dim:
            self.input_proj = nn.Linear(input_dim, hidden_dim)
        else:
            self.input_proj = nn.Identity()

        self.output_layer = nn.Linear(hidden_dim, output_dim)
        
        # Skip connection from input to output (linear projection if dims mismatch)
        self.input_skip = nn.Linear(input_dim, output_dim)
        
    def forward(self, x):
        h = self.input_proj(x)
        input_skip = self.input_skip(x)
        
        # Apply blocks with skip connections every 6 layers
        for block in self.blocks:
            h = h + block(h)  # Residual connection
        
        return self.output_layer(h) + input_skip

class WideResBlock(nn.Module):
    def __init__(self, in_features, width_multiplier=2):
        super().__init__()
        hidden_features = in_features * width_multiplier
        self.wide_path = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, in_features)
        )
        
    def forward(self, x):
        return torch.relu(self.wide_path(x) + x)

class WideResOutputBlock(nn.Module):
    """
    Wide Residual Network Block.
    Matches the 'wide-res' architecture in UAV/III_train_DF_coordination/coordination_model.py
    """
    def __init__(self, input_dim, output_dim, n_resblocks, width_mult, hidden_dim):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        
        # Stack of wide residual blocks
        res_blocks = []
        for _ in range(n_resblocks):
            res_blocks.append(WideResBlock(hidden_dim, width_mult))
        self.res_stack = nn.Sequential(*res_blocks)
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # Skip connection from input to output
        self.skip_connection = nn.Linear(input_dim, output_dim)
        
    def forward(self, x):
        main = self.input_layer(x)
        main = self.res_stack(main)
        main = self.output_projection(main)
        skip = self.skip_connection(x)
        return main + skip

class CoordinationBase(nn.Module):
    """
    Base class containing dimension definitions and common init logic.
    """
    def __init__(self):
        super().__init__()

        # Placement variables (Route A)
        self.placement_dim = 6
        
        # Latent variables (Route B)
        self.latent_dim_out = 17 
        
        self.common_width = 512 # Shared feature width

    def _get_processor_block(self, architecture, input_dim, output_dim, config):
        """Factory for creating the appropriate processing block."""
        if architecture == 'deep-mlp':
            return DeepMLPBlock(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dim=config["hidden_dim"], # width
                hidden_layers=config["hidden_layers"] # depth
            )
        elif architecture == 'wide-res':
            return WideResOutputBlock(
                input_dim=input_dim,
                output_dim=output_dim,
                n_resblocks=config["n_resblocks"],
                width_mult=config["resblock_width_multiplier"],
                hidden_dim=config["hidden_dim"] # width
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")


# ------------------------------------------------------------------------------------------------
#                                           Base GAN
# ------------------------------------------------------------------------------------------------

class Generator(CoordinationBase):
    
    def __init__(self, latent_dim, condition_dim, data_dim, config):
        super().__init__()
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.data_dim = data_dim
        self.config = config
        self.architecture = config.get("architecture", "deep-mlp")

        # 1. Shared Trunk (Latent + Condition -> Common Features)
        input_dim = latent_dim + condition_dim
        
        self.shared_trunk = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, self.common_width),
            nn.ReLU()
        )
        self.input_skip = nn.Linear(input_dim, self.common_width)
        
        # 2. Split Routes
        # Route A: Placement (Interfaces)
        self.placement_head = self._get_processor_block(
            self.architecture, self.common_width, self.placement_dim, config
        )
        
        # Route B: Latents (Wings, Fuselage, Internals)
        self.latent_head = self._get_processor_block(
            self.architecture, self.common_width, self.latent_dim_out, config
        )

    def forward(self, z, c):
        x_in = torch.cat([z, c], dim=1)
        
        # Shared processing
        shared_features = self.shared_trunk(x_in) + self.input_skip(x_in)
        
        # Split generation
        x_placement = self.placement_head(shared_features)
        x_latents = self.latent_head(shared_features)
        
        return torch.cat([x_placement, x_latents], dim=1)

class Discriminator(CoordinationBase):
    
    def __init__(self, data_dim, condition_dim, d_logits_dim, config):
        super().__init__()
        self.data_dim = data_dim
        self.condition_dim = condition_dim
        self.config = config
        self.architecture = config.get("architecture", "deep-mlp")
        
        # Inverse structure: Split inputs -> processed -> merged -> scalar
        
        # 1. Dedicated Input Blocks
        # Route A: Placement
        self.placement_encoder = self._get_processor_block(
            self.architecture, self.placement_dim, self.common_width, config
        )
        
        # Route B: Latents
        self.latent_encoder = self._get_processor_block(
            self.architecture, self.latent_dim_out, self.common_width, config
        )
        
        # 2. Condition processing (simple linear)
        self.cond_encoder = nn.Linear(condition_dim, self.common_width)
        
        # 3. Merged processing
        # Input: placement_feat + latent_feat + cond_feat
        merged_dim = self.common_width * 3
        
        self.merged_head = nn.Sequential(
            nn.Linear(merged_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, d_logits_dim)
        )

    def forward(self, x, c):
        # Split x
        x_placement = x[:, :self.placement_dim]
        x_latents = x[:, self.placement_dim:]
        
        # Encode
        h_place = self.placement_encoder(x_placement)
        h_latent = self.latent_encoder(x_latents)
        h_cond = self.cond_encoder(c)
        
        # Merge
        h = torch.cat([h_place, h_latent, h_cond], dim=1)
        
        return self.merged_head(h)


class BaseConditionalGAN(nn.Module):
    
    def __init__(self, latent_dim, data_dim, condition_dim, d_logits_dim, 
                 hidden_dim, hidden_layers_G, hidden_layers_D, lr_D, lr_G, 
                 noise_mode, latent_scale, device,
                 architecture="deep-mlp", n_resblocks=None, resblock_width_multiplier=None):
        
        super().__init__()

        self.device = device
        self.latent_scale = latent_scale
        self.latent_dim = latent_dim
        self.data_dim = data_dim
        self.condition_dim = condition_dim
        self.d_logits_dim = d_logits_dim         
        self.noise_mode = noise_mode
        
        # Config dictionaries to pass to sub-modules
        self.config_G = {
            "hidden_dim": hidden_dim,
            "hidden_layers": hidden_layers_G,
            "architecture": architecture,
            "n_resblocks": n_resblocks,
            "resblock_width_multiplier": resblock_width_multiplier
        }
        
        self.config_D = {
            "hidden_dim": hidden_dim,
            "hidden_layers": hidden_layers_D,
            "architecture": architecture,
            "n_resblocks": n_resblocks,
            "resblock_width_multiplier": resblock_width_multiplier
        }

        self.generator = Generator(latent_dim, condition_dim, data_dim, self.config_G).to(device)
        self.discriminator = Discriminator(data_dim, condition_dim, d_logits_dim, self.config_D).to(device)

        self.optimizer_G = torch.optim.Adam(self.generator.parameters(), lr=lr_G)
        self.optimizer_D = torch.optim.Adam(self.discriminator.parameters(), lr=lr_D)

    def forward_for_D(self, batch_data, negative_required = False):    

        self.optimizer_D.zero_grad()

        D_output_pos = self.discriminator(batch_data["pos_var"], batch_data["pos_cond"])

        if negative_required:
            D_output_neg = self.discriminator(batch_data["neg_var"], batch_data["neg_cond"])
        else:
            D_output_neg = None

        if self.noise_mode == "gaussian":
            noise = torch.randn(batch_data["pos_var"].shape[0], self.latent_dim, device = self.device)
        elif self.noise_mode == "uniform":
            noise = torch.rand(batch_data["pos_var"].shape[0], self.latent_dim, device = self.device) * 2 * self.latent_scale - self.latent_scale

        fake_cond = batch_data["pos_cond"][torch.randperm(batch_data["pos_cond"].shape[0])]
        fake_G_samples = self.generator(noise, fake_cond)
        
        # Detach to avoid backpropagating discriminator gradients into the generator during D update
        D_output_fake = self.discriminator(fake_G_samples.detach(), fake_cond)

        return D_output_pos, D_output_neg, D_output_fake

    def forward_for_G(self, batch_data):

        self.optimizer_G.zero_grad()

        if self.noise_mode == "gaussian":
            noise = torch.randn(batch_data["pos_var"].shape[0], self.latent_dim, device = self.device)
        elif self.noise_mode == "uniform":
            noise = torch.rand(batch_data["pos_var"].shape[0], self.latent_dim, device = self.device) * 2 * self.latent_scale - self.latent_scale

        fake_cond = batch_data["pos_cond"][torch.randperm(batch_data["pos_cond"].shape[0])]
        fake_G_samples = self.generator(noise, fake_cond)

        D_output_fake = self.discriminator(fake_G_samples, fake_cond)

        return D_output_fake, fake_G_samples
    

    def G_inference(self, z: torch.Tensor, cond: torch.Tensor):
        return self.generator(z, cond)


# ------------------------------------------------------------------------------------------------
#                                        Base VAE
# ------------------------------------------------------------------------------------------------
    
class BaseConditionalVAE(CoordinationBase):

    def __init__(self, data_dim, latent_dim, condition_dim, hidden_dim, lr, device, 
                 hidden_layers_enc=1, hidden_layers_dec=1,
                 architecture="deep-mlp", n_resblocks=None, resblock_width_multiplier=None):
        
        super().__init__()

        self.latent_dim = latent_dim
        self.data_dim = data_dim
        self.condition_dim = condition_dim
        self.device = device
        
        config_enc = {
            "hidden_dim": hidden_dim,
            "hidden_layers": hidden_layers_enc,
            "architecture": architecture,
            "n_resblocks": n_resblocks,
            "resblock_width_multiplier": resblock_width_multiplier
        }
        
        config_dec = {
            "hidden_dim": hidden_dim,
            "hidden_layers": hidden_layers_dec,
            "architecture": architecture,
            "n_resblocks": n_resblocks,
            "resblock_width_multiplier": resblock_width_multiplier
        }
        
        # ------------------------------------------------------------------
        # Encoder: Data + condition --> hidden dim (Split Stream)
        # ------------------------------------------------------------------
        
        # Route A: Placement
        self.enc_placement = self._get_processor_block(architecture, self.placement_dim, self.common_width, config_enc)
        
        # Route B: Latents
        self.enc_latents = self._get_processor_block(architecture, self.latent_dim_out, self.common_width, config_enc)
        
        # Condition Encoding
        self.enc_cond = nn.Linear(condition_dim, self.common_width)
        
        # Merge & Project to Latent Mean/Var
        # Input: placement(common) + latents(common) + cond(common)
        self.enc_merge = nn.Sequential(
            nn.Linear(3 * self.common_width, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # ------------------------------------------------------------------
        # Decoder: Latent + condition --> Data (Split Stream)
        # ------------------------------------------------------------------
        
        # Shared Trunk
        input_dim = latent_dim + condition_dim
        self.dec_shared = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, self.common_width),
            nn.ReLU()
        )
        self.dec_input_skip = nn.Linear(input_dim, self.common_width)
        
        # Route A: Placement
        self.dec_placement = self._get_processor_block(architecture, self.common_width, self.placement_dim, config_dec)
        
        # Route B: Latents
        self.dec_latents = self._get_processor_block(architecture, self.common_width, self.latent_dim_out, config_dec)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.to(self.device)

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------
    def encode(self, x: torch.Tensor, c: torch.Tensor):
        x_placement = x[:, :self.placement_dim]
        x_latents = x[:, self.placement_dim:]
        
        h_place = self.enc_placement(x_placement)
        h_latent = self.enc_latents(x_latents)
        h_cond = self.enc_cond(c)
        
        h = torch.cat([h_place, h_latent, h_cond], dim=1)
        h = self.enc_merge(h)
        
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor):
        std = (0.5 * logvar).exp()
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor, c: torch.Tensor):
        x_in = torch.cat([z, c], dim=1)
        
        shared_features = self.dec_shared(x_in) + self.dec_input_skip(x_in)
        
        out_placement = self.dec_placement(shared_features)
        out_latents = self.dec_latents(shared_features)
        
        return torch.cat([out_placement, out_latents], dim=1)

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        mu, logvar = self.encode(x, c)
        recon = self.decode(self.reparameterize(mu, logvar), c)
        return recon, mu, logvar

    def inference(self, z: torch.Tensor, cond: torch.Tensor):
        return self.decode(z, cond)


# ------------------------------------------------------------------------------------------------
#                                        Base Diffusion U-Net
# ------------------------------------------------------------------------------------------------

class BaseConditionalDiffusionMLP(CoordinationBase):

    def __init__(self, data_dim, condition_dim, hidden_dim, time_emb_dim, lr, device, 
                 hidden_layers=1,
                 architecture="deep-mlp", n_resblocks=None, resblock_width_multiplier=None):
        super().__init__()

        self.data_dim = data_dim
        self.condition_dim = condition_dim
        self.device = device
        
        config = {
            "hidden_dim": hidden_dim,
            "hidden_layers": hidden_layers,
            "architecture": architecture,
            "n_resblocks": n_resblocks,
            "resblock_width_multiplier": resblock_width_multiplier
        }
        
        # ------------------- Encoder Part (Input -> Features) -------------------
        
        # Route A: Placement Encoder
        self.enc_placement = self._get_processor_block(architecture, self.placement_dim, self.common_width, config)
        
        # Route B: Latent Encoder
        self.enc_latents = self._get_processor_block(architecture, self.latent_dim_out, self.common_width, config)
        
        # ------------------- Bottleneck (Features + Cond + Time -> Features) -------------------
        
        # Input: PlaceFeat(common) + LatentFeat(common) + Cond(cond_dim) + Time(time_dim)
        bottleneck_in_dim = self.common_width * 2 + condition_dim + time_emb_dim
        
        self.bottleneck = nn.Sequential(
            nn.Linear(bottleneck_in_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, self.common_width),
            nn.ReLU()
        )
        self.bottleneck_skip = nn.Linear(bottleneck_in_dim, self.common_width)
        
        # ------------------- Decoder Part (Features -> Noise Prediction) -------------------
        
        # Route A: Placement Decoder (Takes Bottleneck + Encoded Placement Skip)
        self.dec_placement = self._get_processor_block(architecture, self.common_width * 2, self.placement_dim, config)
        
        # Route B: Latent Decoder (Takes Bottleneck + Encoded Latent Skip)
        self.dec_latents = self._get_processor_block(architecture, self.common_width * 2, self.latent_dim_out, config)


        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.to(self.device)
        
    def forward(self, x, c, t_emb):
        # 1. Split Input
        x_placement = x[:, :self.placement_dim]
        x_latents = x[:, self.placement_dim:]
        
        # 2. Encode
        h_place = self.enc_placement(x_placement)
        h_latent = self.enc_latents(x_latents)
        
        # 3. Bottleneck
        # Concatenate: [h_place, h_latent, c, t_emb]
        b_in = torch.cat([h_place, h_latent, c, t_emb], dim=1)
        b_out = self.bottleneck(b_in) + self.bottleneck_skip(b_in)
        
        # 4. Decode with Skips
        # Placement: Bottleneck + h_place
        d_place_in = torch.cat([b_out, h_place], dim=1)
        eps_placement = self.dec_placement(d_place_in)
        
        # Latents: Bottleneck + h_latent
        d_latent_in = torch.cat([b_out, h_latent], dim=1)
        eps_latents = self.dec_latents(d_latent_in)
        
        # 5. Output
        return torch.cat([eps_placement, eps_latents], dim=1)
