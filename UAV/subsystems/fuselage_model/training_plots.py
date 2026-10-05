import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_vae_losses(train_losses, mse_recon_losses, kl_losses, lv_losses,
                    kl_weight, lambda_lv, 
                    test_mse_recon_losses, test_kl_losses, test_lv_losses):
    
    window_size = 100
    def moving_average(values):
        return np.convolve(values, np.ones(window_size)/window_size, mode='valid')

    fig, axes = plt.subplots(5, 1, figsize=(12, 18), sharex=True)
    epochs = range(1, len(train_losses) + 1)

    axes[0].plot(epochs, train_losses, alpha=0.3, color='black')
    axes[0].plot(moving_average(epochs), moving_average(train_losses), label='Total Train Loss', color='black')
    axes[0].set_ylabel('Total Loss')
    axes[0].legend()
    axes[0].set_yscale('log')

    axes[1].plot(epochs, mse_recon_losses, alpha=0.3, color='darkblue')
    axes[1].plot(moving_average(epochs), moving_average(mse_recon_losses), label='MSE Reconstruction Loss', color='darkblue')
    axes[1].plot(epochs, test_mse_recon_losses, alpha=0.3, color='lightblue')
    axes[1].plot(moving_average(epochs), moving_average(test_mse_recon_losses), label='Test', color='lightblue')
    axes[1].set_ylabel('MSE Reconstruction Loss')
    axes[1].legend()
    axes[1].set_yscale('log')


    axes[2].plot(epochs, kl_losses, alpha=0.3, color='darkgreen')
    axes[2].plot(moving_average(epochs), moving_average(kl_losses), label='KL Divergence Loss', color='darkgreen')
    axes[2].plot(epochs, test_kl_losses, alpha=0.3, color='lightgreen')
    axes[2].plot(moving_average(epochs), moving_average(test_kl_losses), label='Test', color='lightgreen')
    axes[2].set_ylabel('KL Loss')
    axes[2].legend()
    axes[2].set_yscale('log')

    axes[3].plot(epochs, lv_losses, alpha=0.3, color='darkred')
    axes[3].plot(moving_average(epochs), moving_average(lv_losses), label='Least Volume Loss', color='darkred')
    axes[3].plot(epochs, test_lv_losses, alpha=0.3, color='darkorange')
    axes[3].plot(moving_average(epochs), moving_average(test_lv_losses), label='Test', color='darkorange')
    axes[3].set_ylabel('LV Loss')
    axes[3].legend()
    axes[3].set_yscale('log')
    axes[3].set_xlabel('Epoch')

    stack_data = [
        np.array(mse_recon_losses)/np.array(train_losses),
        np.array(kl_losses)*np.array(kl_weight)/np.array(train_losses),
        np.array(lv_losses)*np.array(lambda_lv)/np.array(train_losses),
    ]
    stack_labels = [
        f'MSE Reconstruction Loss',
        f'KL Divergence Loss',
        f'Least Volume Loss',
    ]
    stack_colors = ['darkblue', 'darkgreen', 'darkred']

    axes[4].stackplot(epochs, stack_data, labels=stack_labels, colors=stack_colors, alpha=0.3)

    axes[4].legend(loc='upper right')
    axes[4].set_ylabel('Weighted Loss Contribution')


    plt.suptitle('VAE Training Losses', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fuselage_vae_losses.png'))
    plt.close()
