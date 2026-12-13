import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from velocity_extraction.utils import *
from velocity_extraction.data import *

from utils.viz import make_recon_img


def _match_fg_slots(model, zs, masks):
    """MONet: hungarian-match foreground slots (1..K-1) frame to frame, same as MonetVelocity.forward, and apply
    the permutation to zs AND masks so each slot keeps its own mask. zs: (1, T, K, D), masks: (T, K, H, W)."""
    model.hungarian_matcher.reset()
    zs, masks = zs.clone(), masks.clone()
    for t in range(zs.shape[1]):
        _, p = model.hungarian_matcher.step(zs[:, t, 1:])  # p: (1, K-1)
        zs[:, t, 1:] = zs[:, t, 1:][:, p[0]]
        masks[t, 1:] = masks[t, 1:][p[0]]
    return zs, masks


def _match_slots_batched(model, zs, masks=None):
    """Frame-to-frame Hungarian matching for a batch of videos, as in the model forward. zs: (B, T, K, D).
    MONet: only foreground slots 1..K-1 are matched and the same permutation is applied to masks (B, T, K, H, W)."""
    model.hungarian_matcher.reset()
    zs = zs.clone()
    if model.name != "mon-v":
        for t in range(zs.shape[1]):
            zs[:, t] = model.hungarian_matcher(zs[:, t])
        return zs, masks
    masks = masks.clone()
    for t in range(zs.shape[1]):
        _, p = model.hungarian_matcher.step(zs[:, t, 1:])                               # (B, K-1)
        zs[:, t, 1:] = torch.gather(zs[:, t, 1:], 1, p[..., None].expand(-1, -1, zs.shape[-1]))
        masks[:, t, 1:] = torch.gather(masks[:, t, 1:], 1, p[..., None, None].expand(-1, -1, *masks.shape[-2:]))
    return zs, masks


def output(model, images, n_img=0):
    """Velocities for a batch of videos images (B, T, C, H, W) in one forward pass.
    Returns (true_pred_imgs, pred_vs): pred_vs (B, T//2, K', 2); true_pred_imgs = [i1, i2, i3, (recon,) pred], each
    (n_img, T//2, C, H, W), computed only for the first n_img videos (None if n_img == 0)."""
    B, T, C, H, W = images.shape
    masks = None
    if model.name == "mon-v":
        x = images.flatten(0, 1)
        log_masks = model._attention_process(x)                                         # (B*T, K, H, W)
        masks = log_masks.exp().unflatten(0, (B, T))
        zs = model._encode(x, log_masks)[-1].unflatten(0, (B, T))                       # posterior means (B, T, K, D)
    elif model.name == "sa-v":
        zs = model.encoder_process(images)
    elif model.name == "tf-velocity":
        enc_out = model.autoencoder.encoder(images.flatten(0, 1), None)                 # (B*T, K, 2D) if vae else (B*T, K, D)
        zs = enc_out[..., :model.args.slot_dim].unflatten(0, (B, T))                    # posterior means (B, T, K, D)
    else:
        raise NotImplementedError(model.name)

    if model.hungarian_matching:
        zs, masks = _match_slots_batched(model, zs, masks)

    zall = zs
    if model.name == "mon-v":
        zs = zs[:, :, 1:, :]
    z1, z2 = zs[:, :-1:2], zs[:, 1:-1:2]
    pred_vs = model.vel_extractor.pooled_v(z1, z2).expand(-1, -1, zs.shape[-2], -1)   # (B, T//2, K', 2)

    true_pred_imgs = None
    if n_img > 0:
        n = min(n_img, B)
        pred_z3 = model.vel_extractor.decode(pred_vs[:n], z2[:n])
        i1, i2, i3 = images[:n, :-1:2], images[:n, 1::2], images[:n, 2::2]
        if model.name == "mon-v":
            z3 = zall[:n, 2::2]                                                         # all slots incl. background
            pred_z3 = torch.cat([z3[:, :, :1], pred_z3], dim=-2)
            m3 = masks[:n, 2::2].flatten(0, 1).unsqueeze(-3)                             # (n*N, K, 1, H, W)
            slots, _ = model._decode(pred_z3.flatten(0, 1))
            pred_imgs = make_recon_img(slots, m3).unflatten(0, (n, -1))
            slots, _ = model._decode(z3.flatten(0, 1))
            recon_imgs = make_recon_img(slots, m3).unflatten(0, (n, -1))
        elif model.name == "tf-velocity":
            z3 = zall[:n, 2::2]
            dec = lambda z: model.autoencoder.decoder(z.flatten(0, 1)).reshape(n, -1, C, H, W)
            pred_imgs, recon_imgs = dec(pred_z3), dec(z3)
        else:
            z3 = zall[:n, 2::2]
            pred_imgs = model.decoder_process(pred_z3)[0]
            recon_imgs = model.decoder_process(z3)[0]
        true_pred_imgs = [i1, i2, i3, recon_imgs, pred_imgs]
    return true_pred_imgs, pred_vs


def output_pairs(model, images, gt_vs=None):
    T, C, H, W = images.shape

    i1, i2 = get_i1_i2(images) # (1, T-1, C, H, W)

    if model.name == "mon-v":
        log_masks = model._attention_process(images)  # (T, K = num slots, H, W)
        masks = log_masks.exp()
        zs = model._encode(images, log_masks)[-1]
        zs = zs.unsqueeze(0) # (1, T, K, D)

        if model.hungarian_matching:
            zs, masks = _match_fg_slots(model, zs, masks)

        z1, z2, bg = zs[:,:-1,1:,:], zs[:,1:,1:,:], zs[:,1:,:1,:]

        pred_vs = model.vel_extractor.encode(z1, z2) # (1, T//2, K, 2)
        pred_z2 = model.vel_extractor.decode(pred_vs, z1)

        pred_z2 = torch.cat([bg,pred_z2], dim=-2) # (1, T//2,)

        slots, _ = model._decode(pred_z2.squeeze(0)) # (T//2, K, C, H, W)
        pred_imgs = make_recon_img(slots, masks[1:].unsqueeze(-3)).unsqueeze(0) # (1, T//2, C, H, W)

    elif model.name == "sa-v":
        encoded = model.encoder(images)
        encoded = encoded.permute(0, 2, 1)
        encoded = encoded.unsqueeze(0)

        if not model.temporal_prop:
            zs = model.slot_attention(encoded)
        else:
            init_slots = None
            zs = []
            for t in range(T):
                z = model.slot_attention(encoded[:, t], init_slots)
                zs.append(z)
                init_slots = z
            zs = torch.stack(zs, dim=1)

        z1, z2 = zs[:,:-1,:,:], zs[:,1:,:,:]

        pred_vs = model.vel_extractor.encode(z1, z2) # (1, T-1, K, 2)
        pred_z2 = model.vel_extractor.decode(pred_vs, z1)

        slots = pred_z2.flatten(0, 2)
        slots = model.spatial_broadcast(slots)
        img_slots, masks = model.decoder(slots)
        img_slots = img_slots.view(-1, model.num_slots, 3, model.width, model.height)
        masks = masks.view(-1, model.num_slots, 1, model.width, model.height)
        masks = masks.softmax(dim=1)

        recon_slots_masked = img_slots * masks
        pred_imgs = recon_slots_masked.sum(dim=1).unsqueeze(0) # (1,T-1, C, H, W)

    else:
        zs = model.autoencoder.encoder(images)
        if model.autoencoder.vae:
            zs = model.autoencoder.sample_zh(zs)[-1]
        zs = zs.unsqueeze(0)

        model.hungarian_matcher.reset()
        for t in range(T):
            zs[:,t] = model.hungarian_matcher(zs[:,t])

        z1, z2 = zs[:,:-1,:,:], zs[:,1:,:,:]
        pred_vs = model.vel_extractor.encode(z1, z2) # (1, T-1, K, 2)
        pred_z2 = model.vel_extractor.decode(pred_vs, z1)

        pred_imgs = model.autoencoder.decoder(pred_z2.squeeze(0)).unsqueeze(0)


    true_pred_imgs = [i1, i2, pred_imgs]

    pred_vs = pred_vs.squeeze(0) # (T-1, K, 2)

    return true_pred_imgs, pred_vs


def save_figures(wandb_run, model, train_dataset, test_dataset, pred_space_plot, pred_images_plot, pred_loops_plot, step):
    model.eval()
    log = dict()

    axes_col = 5

    sample_num = 800
    chunk = 16

    def collect(dataset, title):
        fig, axes = plt.subplots(4, axes_col, figsize=(13, 10), constrained_layout=True)
        fig.suptitle(title)
        axes = axes.flatten()
        n_rows = len(axes) // axes_col
        gts, preds, colors = [], [], []
        drawn = 0

        def draw(true_pred_imgs, b):
            nonlocal drawn
            rand_ind = np.random.randint(0, true_pred_imgs[0].shape[1], size=(1,))[0]
            for j in range(axes_col):
                axes[axes_col*drawn + j].imshow(true_pred_imgs[j][b, rand_ind].permute(1, 2, 0).detach().cpu().numpy(), vmin=0.0, vmax=1.0)
                axes[axes_col*drawn + j].set_title(f"true i{min(j+1, 3)}" if j < 3 else f"pred i{min(axes_col-1, 3)}")
                if j == 0: axes[axes_col*drawn + j].set_ylabel(f"sample {drawn+1}", fontsize=12, rotation=90, labelpad=15)
                if j == 3 and axes_col > 4: axes[axes_col*drawn + j].set_title(f"recon i{j}")
            drawn += 1

        indices = np.random.randint(0, len(dataset), size=(sample_num,))
        with torch.no_grad():
            if model.use_input_pairs:   # rarely used path: one video at a time
                for index in indices:
                    images, gt_vs = dataset[index]
                    true_pred_imgs, pred_vs = output_pairs(model, images[:, :3].cuda(), gt_vs)
                    gts.append(gt_vs.cpu().numpy()); preds.append(pred_vs.cpu().numpy()); colors.append(dataset.cmap(gt_vs.cpu()))
                    if drawn < n_rows: draw(true_pred_imgs, 0)
            else:
                for c0 in range(0, sample_num, chunk):
                    items = [dataset[int(i)] for i in indices[c0:c0 + chunk]]
                    images = torch.stack([it[0][:, :3] for it in items]).cuda()
                    true_pred_imgs, pred_vs = output(model, images, n_img=n_rows - drawn)
                    for b, (_, gt_vs) in enumerate(items):
                        gt_vs = gt_vs[::2, :]
                        gts.append(gt_vs.cpu().numpy()); preds.append(pred_vs[b].cpu().numpy()); colors.append(dataset.cmap(gt_vs.cpu()))
                        if true_pred_imgs is not None and b < true_pred_imgs[0].shape[0]:
                            draw(true_pred_imgs, b)
        return fig, gts, preds, colors

    fig1, train_gt_velocities, train_predicted_velocities, train_colors = collect(train_dataset, 'training set images')
    fig2, test_gt_velocities, test_predicted_velocities, test_colors = collect(test_dataset, 'testing set images')
    pred_vs = torch.as_tensor(test_predicted_velocities[-1])


    XY_SCALE = 0.3

    axes_col = 1 + pred_vs.shape[-2]
    
    fig7, axes7 = plt.subplots(4, axes_col, figsize=(5*axes_col, 22))
    axes7 = axes7.flatten()

    fig7.suptitle('Training Velocity Loop', y=1.0)

    for i in range(len(axes7)//axes_col):
        for j in range(axes_col):
            axes7[axes_col*i+j].axis([0, XY_SCALE, 0, XY_SCALE])

        # ---------- GT ----------
        gt_v = train_gt_velocities[i] # (T-1, 2)

        gt_pos = np.zeros((len(gt_v) + 1, 2))
        gt_pos[1:] = np.cumsum(gt_v, axis=0)
        gt_center = np.mean(gt_pos, axis=0)
        gt_pos += 0.5*XY_SCALE - gt_center

        axes7[axes_col*i].quiver(
            gt_pos[:-1, 0], gt_pos[:-1, 1],
            gt_v[:, 0], gt_v[:, 1],
            angles='xy',
            scale_units='xy',
            scale=1,
            color='limegreen',
            width=0.005
        )
        axes7[axes_col*i].plot(gt_pos[0:1, 0], gt_pos[0:1, 1], 'X', color = 'red', alpha=0.5)
        axes7[axes_col*i].plot(gt_pos[1:-1, 0], gt_pos[1:-1, 1], '', alpha=0.5)
        axes7[axes_col*i].plot(gt_pos[-1:, 0], gt_pos[-1:, 1], 'X', alpha=0.5)
        axes7[axes_col*i].set_title('true')
        axes7[axes_col*i].set_ylabel(f'sample {i+1}')
        axes7[axes_col*i].set_aspect('equal')
        axes7[axes_col*i].set_facecolor('#EAEAF2')
        axes7[axes_col*i].grid(True, color='white', linewidth=1.2)
        axes7[axes_col*i].set_axisbelow(True)

        # ---------- Pred ----------
        pred_vs = train_predicted_velocities[i] # (T-1, K, 2)

        for k in range(axes_col-1):
            pred_v = pred_to_true(pred_vs[:, k], estimate_A_pred_to_true(pred_vs[:, k], gt_v)) # (T-1, 2)

            pred_pos = np.zeros((len(pred_v) + 1, 2))
            pred_pos[1:] = np.cumsum(pred_v, axis=0)
            pred_pos += 0.5*XY_SCALE - gt_center

            axes7[axes_col*i+k+1].quiver(
            pred_pos[:-1, 0], pred_pos[:-1, 1],
            pred_v[:, 0], pred_v[:, 1],
            angles='xy',
            scale_units='xy',
            scale=1,
            color='dodgerblue',
            width=0.005
            )

            axes7[axes_col*i+k+1].plot(pred_pos[0:1, 0], pred_pos[0:1, 1],'X', color = 'red', alpha=0.5)
            axes7[axes_col*i+k+1].plot(pred_pos[1:-1, 0], pred_pos[1:-1, 1], '', alpha=0.5)
            axes7[axes_col*i+k+1].plot(pred_pos[-1:, 0], pred_pos[-1:, 1], 'X', color = 'red', alpha=0.5)
            axes7[axes_col*i+k+1].set_title(f'predicted slot {k+1}')
            axes7[axes_col*i+k+1].set_aspect('equal')
            axes7[axes_col*i+k+1].set_facecolor('#EAEAF2')
            axes7[axes_col*i+k+1].grid(True, color='white', linewidth=1.2)
            axes7[axes_col*i+k+1].set_axisbelow(True)

    plt.tight_layout()

    fig8, axes8 = plt.subplots(4, axes_col, figsize=(5*axes_col, 22))
    axes8 = axes8.flatten()

    fig8.suptitle('Testing Velocity Loop', y=1.0)

    for i in range(len(axes8)//axes_col):
            for j in range(axes_col):
                axes8[axes_col*i+j].axis([0, XY_SCALE, 0, XY_SCALE])

            # ---------- GT ----------
            gt_v = test_gt_velocities[i] # (T-1, 2)

            gt_pos = np.zeros((len(gt_v) + 1, 2))
            gt_pos[1:] = np.cumsum(gt_v, axis=0)
            gt_center = np.mean(gt_pos, axis=0)
            gt_pos += 0.5*XY_SCALE - gt_center

            axes8[axes_col*i].quiver(
                gt_pos[:-1, 0], gt_pos[:-1, 1],
                gt_v[:, 0], gt_v[:, 1],
                angles='xy',
                scale_units='xy',
                scale=1,
                color='limegreen',
                width=0.005
            )
            axes8[axes_col*i].plot(gt_pos[0:1, 0], gt_pos[0:1, 1], 'X', color = 'red', alpha=0.5)
            axes8[axes_col*i].plot(gt_pos[1:-1, 0], gt_pos[1:-1, 1], '', alpha=0.5)
            axes8[axes_col*i].plot(gt_pos[-1:, 0], gt_pos[-1:, 1], 'X', alpha=0.5)
            axes8[axes_col*i].set_title('true')
            axes8[axes_col*i].set_ylabel(f'sample {i+1}')
            axes8[axes_col*i].set_aspect('equal')
            axes8[axes_col*i].set_facecolor('#EAEAF2')
            axes8[axes_col*i].grid(True, color='white', linewidth=1.2)
            axes8[axes_col*i].set_axisbelow(True)

            # ---------- Pred ----------
            pred_vs = test_predicted_velocities[i] # (T-1, K, 2)

            for k in range(axes_col-1):
                pred_v = pred_to_true(pred_vs[:,k], estimate_A_pred_to_true(pred_vs[:,k], gt_v))

                pred_pos = np.zeros((len(pred_v) + 1, 2))
                pred_pos[1:] = np.cumsum(pred_v, axis=0)
                pred_pos += 0.5*XY_SCALE - gt_center

                axes8[axes_col*i+k+1].quiver(
                pred_pos[:-1, 0], pred_pos[:-1, 1],
                pred_v[:, 0], pred_v[:, 1],
                angles='xy',
                scale_units='xy',
                scale=1,
                color='dodgerblue',
                width=0.005
                )

                axes8[axes_col*i+k+1].plot(pred_pos[0:1, 0], pred_pos[0:1, 1],'X', color = 'red', alpha=0.5)
                axes8[axes_col*i+k+1].plot(pred_pos[1:-1, 0], pred_pos[1:-1, 1], '', alpha=0.5)
                axes8[axes_col*i+k+1].plot(pred_pos[-1:, 0], pred_pos[-1:, 1], 'X', color = 'red', alpha=0.5)
                axes8[axes_col*i+k+1].set_title(f'predicted slot {k+1}')
                axes8[axes_col*i+k+1].set_aspect('equal')
                axes8[axes_col*i+k+1].set_facecolor('#EAEAF2')
                axes8[axes_col*i+k+1].grid(True, color='white', linewidth=1.2)
                axes8[axes_col*i+k+1].set_axisbelow(True)

    plt.tight_layout()


    train_gt_velocities = np.concatenate(train_gt_velocities, axis=0)
    test_gt_velocities = np.concatenate(test_gt_velocities, axis=0)

    train_predicted_velocities = np.concatenate(train_predicted_velocities, axis=0)
    test_predicted_velocities = np.concatenate(test_predicted_velocities, axis=0)

    ###
    train_predicted_velocities = train_predicted_velocities[:, 0]
    test_predicted_velocities = test_predicted_velocities[:, 0]
    ###

    fig3 = plotly_scatter(train_gt_velocities, np.concatenate(train_colors, axis=0), 'training set: true velocity space')
    fig4 = plotly_scatter(test_gt_velocities, np.concatenate(test_colors, axis=0), 'testing set: true velocity space')
    fig5 = plotly_scatter(train_predicted_velocities, np.concatenate(train_colors, axis=0), 'training set: predicted velocity space')
    fig6 = plotly_scatter(test_predicted_velocities, np.concatenate(test_colors, axis=0), 'testing set: predicted velocity space')

    if pred_space_plot:
        log['images_train_true_velocity_space'] = wandb.Html(plotly.io.to_html(fig3))
        log['images_test_true_velocity_space'] = wandb.Html(plotly.io.to_html(fig4))
        log['images_train_pred_velocity_space'] = wandb.Html(plotly.io.to_html(fig5))
        log['images_test_pred_velocity_space'] = wandb.Html(plotly.io.to_html(fig6))

    if pred_images_plot:
        log['images_train_images_plot'] = wandb.Image(fig1)
        log['images_test_images_plot'] = wandb.Image(fig2)

    if pred_loops_plot:
        log['images_train_loops_plot'] = wandb.Image(fig7)
        log['images_test_loops_plot'] = wandb.Image(fig8)



    plt.close('all')

    wandb_run.log(log, step=step)

    model.train()
