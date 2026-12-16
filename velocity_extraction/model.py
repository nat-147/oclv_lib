import torch
from torch import nn

from velocity_extraction.utils import mse_loss_fn, cosine_dissim


class VelocityExtractor(nn.Module):
    """Velocity extractor on matched slot pairs.

    pool=True  : one velocity per frame pair, shared by all slots. z1 and z2 are pooled with learned slot weights
                 w_k = softmax_k(score([z1_k, z2_k])) (the same weights for both frames), v = tanh(MLP([z1_bar, z2_bar])).
    pool=False : one velocity per slot, v_k = sigmoid(gate([z1_k, z2_k])) * tanh(MLP([z1_k, z2_k])); the gate lets a
                 slot switch its velocity off (empty slots learn a gate near 0). The prediction, shortcut and loop
                 losses then act per slot.
    diff_input : the velocity MLP reads z2 - z1 instead of cat[z1, z2] (the pooling scores / gate still read the
                 concatenation), so the same change of z gives the same velocity for every object.
    linear_transition : the transition is z' = z + B v (B: bias-free linear map v_dim -> slot_dim) instead of
                 z + MLP([z; v]), so every frame-to-frame change of a matched slot must be a linear function of v.
    linear_encoder : the velocity is v = tanh(A x) with a single linear layer A (x = cat[z1, z2], or z2 - z1 with
                 diff_input) instead of a two-layer MLP, so the velocity must be a linear readout of the slots.
    hidden_dim : hidden width of the pooling score / gate and transition MLPs (None: 2 * slot_dim; runs before
                 2026-12-13 used 4 * slot_dim, see models.utils.legacy_vel_defaults).
    enc_hidden_dim : hidden width of the velocity encoder MLP (None: same as hidden_dim).
    pool_hidden_dim : hidden width of the pooling-score / gate MLP (None: same as hidden_dim).
    """
    def __init__(self, slot_dim, v_dim, loss_weights, num_slots, use_input_pairs=False, pool=True, diff_input=True, linear_transition=False, linear_encoder=False,
                 hidden_dim=None, enc_hidden_dim=None, pool_hidden_dim=None):
        super().__init__()

        self.pool = bool(pool)
        self.diff_input = bool(diff_input)
        self.linear_transition = bool(linear_transition)
        self.linear_encoder = bool(linear_encoder)
        self.loss_weights = loss_weights
        self.use_input_pairs = use_input_pairs

        hidden_dim = int(hidden_dim) if hidden_dim else 2*slot_dim
        enc_hidden_dim = int(enc_hidden_dim) if enc_hidden_dim else hidden_dim
        pool_hidden_dim = int(pool_hidden_dim) if pool_hidden_dim else hidden_dim

        v_in = slot_dim if self.diff_input else 2*slot_dim
        if self.linear_encoder:
            self.get_v = nn.Sequential(nn.Linear(v_in, v_dim), nn.Tanh())
        else:
            self.get_v = nn.Sequential(
                    nn.Linear(v_in, enc_hidden_dim),
                    nn.ReLU(),
                    nn.Linear(enc_hidden_dim, v_dim),
                    nn.Tanh(),
                    )

        if self.pool:   # learned slot weights for pooling z
            self.pool_score = nn.Sequential(nn.Linear(2*slot_dim, pool_hidden_dim), nn.ReLU(), nn.Linear(pool_hidden_dim, 1))
        else:           # per-slot velocity gate
            self.gate_net = nn.Sequential(nn.Linear(2*slot_dim, pool_hidden_dim), nn.ReLU(), nn.Linear(pool_hidden_dim, 1))

        if self.linear_transition:
            self.lin_trans = nn.Linear(v_dim, slot_dim, bias=False)
        else:
            self.combine = nn.Sequential(
                nn.Linear(slot_dim + v_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, slot_dim),
            )


    def encode(self, z1, z2):
        v = self.get_v(z2 - z1 if self.diff_input else torch.cat([z1, z2], dim=-1))

        return v

    def attn_weights(self, z1, z2):
        """Pooling weights (pool=True): softmax over slots of score([z1_k, z2_k]), shape (B, N, K, 1)."""
        return torch.softmax(self.pool_score(torch.cat([z1, z2], dim=-1)), dim=-2)

    def gate(self, z1, z2):
        """Velocity gate (pool=False): sigmoid(gate([z1_k, z2_k])), shape (B, N, K, 1)."""
        return torch.sigmoid(self.gate_net(torch.cat([z1, z2], dim=-1)))

    def pooled_v(self, z1, z2):
        """Velocities from slot pairs z1, z2 (B, N, K, D): (B, N, 1, v_dim) if pool else (B, N, K, v_dim)."""
        if self.pool:
            w = self.attn_weights(z1, z2)
            return self.encode((w * z1).sum(dim=-2, keepdim=True), (w * z2).sum(dim=-2, keepdim=True))
        return self.gate(z1, z2) * self.encode(z1, z2)

    def decode(self, v, z1): 
        if self.linear_transition:
            return z1 + self.lin_trans(v)
        z2 = self.combine(torch.cat([z1, v], dim=-1)) + z1

        return z2
        

    def isometry_loss_fn(self, pred_vs, similarity_img1, similarity_img2, threshold=1e-3, weight=1e-2):
        if pred_vs.numel() == 0:
            return 0

        isometry_numerator = torch.norm(pred_vs, p=2, dim=-1).flatten()

        isometry_denominator = cosine_dissim(
            similarity_img1,
            similarity_img2,
        ).flatten()
        
        close_points = isometry_denominator < threshold

        if close_points.sum() > 1:
            isometry_loss = weight * torch.var(isometry_numerator[close_points])
        else:
            isometry_loss = torch.tensor(0).float().cuda()

        if isometry_loss.isnan().item():
            breakpoint()

        return isometry_loss.squeeze()

    
    def compute_loss(self, true_z, loss_weights):
        true_z1, true_z2, true_z3 = true_z[:,0:-1:2,:,:], true_z[:,1:-1:2,:,:], true_z[:,2::2,:,:]

        pred_v_z1_z2 = self.pooled_v(true_z1, true_z2).expand(-1,-1, true_z.shape[-2], -1)
        pred_z3 = self.decode(pred_v_z1_z2, true_z2)

        # NOTE: pred_vs[:, :-1, :] describes inferred velocities from i2 -> i3 and pred_vs[:, 1:, :] describes inferred velocities from i3 -> i4
        # detach_target (default off): no gradient into the prediction targets
        tgt = (lambda t: t.detach()) if loss_weights.get('detach_target', False) else (lambda t: t)

        '''
        image prediction loss
        '''
        z_pred_loss = mse_loss_fn(pred_z3, tgt(true_z3), weight=loss_weights['z_pred_loss_weight'])

        '''
        loop closure loss
        '''
        pred_v_z1_z2_sum = pred_v_z1_z2.sum(dim=1)
        loop_loss =  mse_loss_fn(pred_v_z1_z2_sum, torch.zeros_like(pred_v_z1_z2_sum).cuda(), weight=loss_weights['loop_loss_weight'])

        '''
        shortcut estimation loss
        '''
        true_z4 = true_z2[:, 1:]
        pred_v_z2_z4 = pred_v_z1_z2[:, :-1, :, :] + pred_v_z1_z2[:, 1:, :, :]
        shortcut_loss = (
            mse_loss_fn(
                self.decode(pred_v_z2_z4, true_z2[:, :-1, :, :]),
                tgt(true_z4),
                weight=loss_weights['shortcut_loss_weight'],
                ) + \
            mse_loss_fn(
                self.decode(-pred_v_z2_z4, true_z4),
                tgt(true_z2[:, :-1, :, :]),
                weight=loss_weights['shortcut_loss_weight'],
                )
        )

        '''
        isometry loss
        '''
        isometry_loss = self.isometry_loss_fn(
            pred_v_z1_z2, true_z1, true_z2,
            threshold=loss_weights['isometry_similarity_threshold'],
            weight=loss_weights['isometry_loss_weight'],
            )

        loss_dict = {
            'z_pred_loss' : z_pred_loss,
            'loop_loss' : loop_loss,
            'shortcut_loss' : shortcut_loss,
            'isometry_loss' : isometry_loss,
            'step_ratio_loss' : self.step_ratio_loss_fn(pred_z3, true_z2, loss_weights),
            'transition_loss' : self.transition_loss_fn(pred_z3, true_z2, loss_weights),
        }

        return loss_dict, pred_z3

    @staticmethod
    def step_ratio_loss_fn(pred_z, z, loss_weights):
        """Size of the decoder's step |decode(v, z_k) - z_k| relative to the distance from z_k to the other slots of
        the same frame (softmin over them), averaged over slots: w * mean(relu(ratio - margin)).
        loss_weights: step_ratio_loss_weight (0 = off), step_ratio_margin (default 0), step_ratio_tau (softmin
        temperature relative to the frame's mean inter-slot distance, default 0.1). Gradients flow into the step and
        into the inter-slot distances (pushing slots apart), not into the temperature. The distance is floored at 5% of
        the frame's mean inter-slot distance."""
        w = float(loss_weights.get('step_ratio_loss_weight', 0.0) or 0.0)
        if w <= 0:
            return torch.zeros((), device=z.device)
        K = z.shape[-2]
        step = (pred_z - z).norm(dim=-1)                                         # (B, T, K)
        diff = z.unsqueeze(-2) - z.unsqueeze(-3)                                 # (B, T, K, K, D)
        d = ((diff ** 2).sum(-1) + 1e-12).sqrt()                                 # finite gradient on the diagonal
        eye = torch.eye(K, dtype=torch.bool, device=z.device)
        d_off = d.masked_fill(eye, 0.0)
        mean_d = (d_off.sum((-1, -2)) / (K * (K - 1))).detach()[..., None]       # (B, T, 1) frame's mean inter-slot distance
        tau = float(loss_weights.get('step_ratio_tau', 0.1)) * mean_d[..., None]
        att = torch.softmax((-d / tau).masked_fill(eye, float('-inf')), dim=-1)   # softmin over the other slots
        denom = (att * d_off).sum(-1)                                            # (B, T, K)
        ratio = step / torch.maximum(denom, 0.05 * mean_d)                        # floor: near-duplicate slots don't blow up
        return w * torch.relu(ratio - float(loss_weights.get('step_ratio_margin', 0.0))).mean()


    @staticmethod
    def transition_loss_fn(pred_z, z, loss_weights):
        """Squared, per-dimension version of step_ratio_loss_fn (same denominator):
        w * mean_{B,T,K}( relu(|decode(v, z_k) - z_k| / D_k - margin)^2 ) / D_dim, which for margin 0 equals
        w * mean_{B,T,K,dim}( ((decode(v, z_k) - z_k) / D_k)^2 ), i.e. the same normalisation as the z_pred MSE.
        D_k = softmin_j |z_k - z_j| over the other slots of the frame (temperature transition_tau * frame mean
        inter-slot distance, detached), floored at 5% of that mean; gradients flow into D_k.
        loss_weights: transition_loss_weight (0 = off), transition_margin (default 0), transition_tau (default 0.1)."""
        w = float(loss_weights.get('transition_loss_weight', 0.0) or 0.0)
        if w <= 0:
            return torch.zeros((), device=z.device)
        K, dim = z.shape[-2], z.shape[-1]
        step = (pred_z - z).norm(dim=-1)                                         # (B, T, K)
        diff = z.unsqueeze(-2) - z.unsqueeze(-3)
        d = ((diff ** 2).sum(-1) + 1e-12).sqrt()
        eye = torch.eye(K, dtype=torch.bool, device=z.device)
        d_off = d.masked_fill(eye, 0.0)
        mean_d = (d_off.sum((-1, -2)) / (K * (K - 1))).detach()[..., None]
        tau = float(loss_weights.get('transition_tau', 0.1)) * mean_d[..., None]
        att = torch.softmax((-d / tau).masked_fill(eye, float('-inf')), dim=-1)
        denom = torch.maximum((att * d_off).sum(-1), 0.05 * mean_d)
        r = torch.relu(step / denom - float(loss_weights.get('transition_margin', 0.0)))
        return w * (r ** 2).mean() / dim

    def compute_loss_pairs(self, true_z, loss_weights):
        true_z1, true_z2 = true_z[:, :-1, :, :], true_z[:, 1:, :, :]

        pred_vs_z1_z2 = self.encode(true_z)
        pred_z2 = self.decode(pred_vs_z1_z2, true_z1)

        true_z3 = true_z2[:, 1:]
        pred_vs_z1_z3 = pred_vs_z1_z2[:, :-1, :, :] + pred_vs_z1_z2[:, 1:, :, :]


        # NOTE: pred_vs[:, :-1, :] describes inferred velocities from i2 -> i3 and pred_vs[:, 1:, :] describes inferred velocities from i3 -> i4
        '''
        image prediction loss
        '''
        z_pred_loss = mse_loss_fn(pred_z2, true_z2, weight=loss_weights['z_pred_loss_weight'])
        
        '''
        loop closure loss
        '''
        pred_vs_z1_z2_sum = pred_vs_z1_z2.sum(dim=1)

        loop_loss = mse_loss_fn(pred_vs_z1_z2_sum, torch.zeros_like(pred_vs_z1_z2_sum).cuda(), weight=loss_weights['loop_loss_weight'])

        '''
        shortcut estimation loss
        '''      
        shortcut_loss = (
            
            mse_loss_fn(
                self.decode(pred_vs_z1_z3, true_z1[:, :-1, :, :]),
                true_z3,
                weight=loss_weights['shortcut_loss_weight'],
                ) + \
            mse_loss_fn(
                self.decode(-pred_vs_z1_z3, true_z3),
                true_z1[:, :-1, :, :],
                weight=loss_weights['shortcut_loss_weight'],
                )
        )
        
        '''
        isometry loss
        '''
        isometry_loss = self.isotropy_loss_fn(
            pred_vs_z1_z2, true_z1, true_z2,
            
            threshold=loss_weights['isometry_similarity_threshold'],
            weight=loss_weights['isometry_loss_weight'],
            )

        loss_dict = {
            'z_pred_loss' : z_pred_loss,
            'loop_loss' : loop_loss,
            'shortcut_loss' : shortcut_loss,
            'isometry_loss' : isometry_loss,
        }

        return loss_dict, pred_z2



    def forward(self, z):
        if self.use_input_pairs:
            losses, pred_z = self.compute_loss_pairs(z, self.loss_weights)
        else:
            losses, pred_z = self.compute_loss(z, self.loss_weights)

        return losses, pred_z