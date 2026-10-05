import torch
import torch.nn as nn

# Number of input/output dimensions (DOFs for fuselage)
IO_DIM = 15

# Latent dimension
LATENT_DIM = 4

spectral_norm = True

fuselage_constants = {
    'aspect_ratio_front': 1/0.3,
    'aspect_ratio_rear': 1/0.3,
    'wingbase_x_front': 0.0,
    'wingbase_z_front': 0.0,
    'delta_z_bottom_bulge_nose': 0.0,
    'delta_y_bulge_nose': 0.0,
    'grad_multiplier_x1_bridge': 0.5,
    'grad_multiplier_x2_bridge': 0.5,
    'grad_multiplier_x_1_nose': 0.4,
    'delta_z_tip_nose': 0.0,
    'bulge_factor_nose': 0.6
}

train_columns = [
    'boundingbox_b_front', 'Z_roof_front', 'Z_floor_front',
    'dihedral_angle_front', 'wingbase_y_front',
    'grad_multiplier_front', 'boundingbox_b_rear', 'Z_roof_rear', 'Z_floor_rear',
    'dihedral_angle_rear', 'wingbase_x_rear', 'wingbase_y_rear', 'wingbase_z_rear',
    'delta_x_tip_nose', 'delta_z_top_bulge_nose',
]

class VAE(nn.Module):
    def __init__(self, input_dim=IO_DIM, latent_dim=LATENT_DIM, device=None, use_spectral_norm: bool = spectral_norm):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.device = device if device is not None else torch.device("cpu")
        self.use_spectral_norm = use_spectral_norm

        # Encoder
        self.encoder = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(input_dim, 128)) if self.use_spectral_norm else nn.Linear(input_dim, 128), nn.ReLU(),
            nn.utils.spectral_norm(nn.Linear(128, 64)) if self.use_spectral_norm else nn.Linear(128, 64), nn.ReLU(),
            nn.utils.spectral_norm(nn.Linear(64, 32)) if self.use_spectral_norm else nn.Linear(64, 32), nn.ReLU(),
        )

        self.encoder_skip = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(input_dim, 32)) if self.use_spectral_norm else nn.Linear(input_dim, 32), nn.ReLU(),
        )

        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)

        # Decoder with spectral normalization for smoother mapping
        self.decoder = nn.Sequential(
             nn.Linear(latent_dim, 32), nn.ReLU(),
            nn.utils.spectral_norm(nn.Linear(32, 64)) if self.use_spectral_norm else nn.Linear(32, 64), nn.ReLU(),
            nn.utils.spectral_norm(nn.Linear(64, 128)) if self.use_spectral_norm else nn.Linear(64, 128), nn.ReLU(),
            nn.utils.spectral_norm(nn.Linear(128, input_dim)) if self.use_spectral_norm else nn.Linear(128, input_dim)
        )

        self.decoder_skip = nn.Sequential(  
            nn.utils.spectral_norm(nn.Linear(latent_dim, input_dim)) if self.use_spectral_norm else nn.Linear(latent_dim, input_dim), nn.ReLU(),
        )

    def encode(self, x):
        h = self.encoder(x)
        skip = self.encoder_skip(x)
        return self.fc_mu(h+skip), self.fc_logvar(h+skip)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.decoder(z)
        skip = self.decoder_skip(z)
        return h+skip

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar, z


