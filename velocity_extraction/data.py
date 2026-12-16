import os
import shutil

import torch
import numpy as np
import matplotlib as mp
from PIL import Image
Image.ANTIALIAS = Image.LANCZOS

from torch.utils.data import Dataset
from spriteworld import sprite, renderers

from velocity_extraction.utils import convert_range


def _check_dataset_config(config_path, expected):
    """Refuse to touch an existing dataset whose config.txt differs from the requested one.
    (Previously the whole directory was rmtree'd and regenerated, which silently destroyed shared data.)"""
    with open(config_path, 'r') as f:
        found = f.read()[:-1]
    if found == expected:
        return
    old = dict(l.split(': ', 1) for l in found.splitlines() if ': ' in l)
    new = dict(l.split(': ', 1) for l in expected.splitlines() if ': ' in l)
    diff = {k: (old.get(k), new.get(k)) for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)}
    raise RuntimeError(
        f"Dataset config mismatch for {os.path.dirname(config_path)} (on disk -> requested): {diff}. "
        "Not deleting existing data. Use the matching dataset args, point dataset_path at a new directory, "
        "or remove the directory yourself if it really should be regenerated."
    )



class ContinuousShiftingLoops(Dataset):
    """Common parent of the closed-loop video datasets (Sprites, Clevr).

    Shared parts: split bookkeeping (train / test, or train / valid / test when num_validation > 0), the on-disk
    layout <path>/{train,valid,test}/{images,vs}_{i}.pt with a config.txt guard, DDP-safe generation (only rank 0
    writes), the closed random-walk path, area-uniform placement inside the group disk, and loading.
    Placement follows CLEVR: positions are uniform over the area of the disk around the group center, and a scene
    is accepted only if every object keeps at least `vis_min` of its own pixels visible (otherwise it is resampled).
    For CLEVR this runs inside Blender (clevr/gen_loop_scenario.py: --vis_min); sprites do it in Python below.
    Subclasses implement generate_dataset(num_sets) and __repr__ (the config.txt content).
    """

    def _init_splits(self, num_training, num_testing, num_validation, split, train):
        self.num_training = int(num_training)
        self.num_testing = int(num_testing)
        # num_validation > 0: 3-way split (valid used during training); 0: the original train / test split
        self.num_validation = int(num_validation or 0)
        self.split = split or ('train' if train else 'test')
        assert self.split in ('train', 'valid', 'test'), self.split
        assert self.split != 'valid' or self.num_validation > 0, 'valid split needs num_validation > 0'

    def _split_range(self):
        n_tr, n_va, n_te = self.num_training, self.num_validation, self.num_testing
        return {'train': (0, n_tr), 'valid': (n_tr, n_va), 'test': (n_tr + n_va, n_te)}[self.split]

    @staticmethod
    def _dist_rank_and_world_size():
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank(), torch.distributed.get_world_size()
        return 0, 1

    @staticmethod
    def _dist_barrier(world_size):
        if world_size > 1:
            torch.distributed.barrier()

    def create_dirs(self):
        os.makedirs(self.path, exist_ok=True)
        os.makedirs(os.path.join(self.path, 'train'), exist_ok=True)
        os.makedirs(os.path.join(self.path, 'test'), exist_ok=True)
        if self.num_validation > 0:
            os.makedirs(os.path.join(self.path, 'valid'), exist_ok=True)

    def create_config(self):
        with open(self.config_path, 'w') as f:
            print(self, file=f)

    def _check_or_create_config(self):
        """rank 0 only: create the directories and config.txt, or refuse if the existing config.txt differs."""
        self.create_dirs()
        if os.path.isfile(self.config_path):
            _check_dataset_config(self.config_path, repr(self))
        else:
            self.create_config()

    @staticmethod
    def generate_closed_path_np(rng, random_walk_length, r_norm, max_shift, repeat_twice, max_tries_num):
        """Closed loop: a random walk of random_walk_length steps (v ~ U(-max_shift, max_shift)^2, each step applied
        for two frames if repeat_twice) followed by the same steps negated. Centered at 0.5; accepted only if its
        extent stays below 1 - 1.5 r_norm. Returns (positions (T, 2), velocities (T-1, 2)) or None."""
        for _ in range(max_tries_num):
            gt_v = rng.uniform(-max_shift, max_shift, size=(random_walk_length, 2))
            if repeat_twice:
                gt_v = np.repeat(gt_v, 2, axis=0)
            gt_v = np.concatenate([gt_v, -gt_v], axis=0)
            gt_pos = np.zeros((len(gt_v) + 1, 2))
            gt_pos[1:] = np.cumsum(gt_v, axis=0)
            gt_pos += 0.5 - np.mean(gt_pos, axis=0)
            if all(np.max(gt_pos, axis=0) - np.min(gt_pos, axis=0) < 1 - 1.5*r_norm):
                return gt_pos, gt_v
        return None

    def generate_closed_path(self, random_walk_length, r_norm, max_shift, repeat_twice):
        """Same as generate_closed_path_np with the global numpy RNG (the original sprites behaviour)."""
        return self.generate_closed_path_np(np.random, random_walk_length, r_norm, max_shift, repeat_twice,
                                            self.max_tries_num)

    @staticmethod
    def sample_in_disk(rng, center, radius):
        """Uniform over the area of the disk (CLEVR placement; r = radius sqrt(u), not radius u)."""
        ang = rng.uniform(0, 2*np.pi)
        r = max(0.0, radius) * np.sqrt(rng.uniform())
        return center + np.array([r*np.cos(ang), r*np.sin(ang)], dtype=float)

    def __len__(self):
        return len(self.seeds)

    def __getitem__(self, index):
        assert 0 <= index < len(self.seeds), index
        images_path = os.path.join(self.path, self.split, f'images_{index}.pt')
        vs_path = os.path.join(self.path, self.split, f'vs_{index}.pt')
        assert os.path.exists(images_path) and os.path.exists(vs_path), images_path
        images = torch.load(images_path, weights_only=True)
        gt_vs = torch.load(vs_path, weights_only=True)
        if images.dtype == torch.uint8:   # CLEVR stores uint8 RGB + integer mask; sprites store float RGB in [0, 1]
            images = images.float()
            images[:, :3] /= 255.0

        if self.data_to_ocl:
            output = {}
            output["image"] = images
            output["velocity"] = gt_vs
            output["is_foreground"] = torch.ones(self.total_path_length, self.max_num_objects, 1)
            output["is_foreground"][:, :self.num_background_objects] = 0.0
            output["is_modified"] = output["is_foreground"].unsqueeze(-1)
            return output
        return images, gt_vs

    def cmap(self, X):
        # X is a N x 2 matrix

        colormap = mp.cm.ScalarMappable(mp.colors.Normalize(vmin=0.0, vmax=1.0), cmap='hsv')

        r = torch.sqrt(X[:, 0]**2 + X[:, 1]**2)
        r = convert_range(r, (0, (2 * 0.1**2)**0.5), (0, 1))
        theta = torch.atan2(X[:, 1], X[:, 0])
        theta = convert_range(theta, (-torch.pi, torch.pi), (0, 1))

        colors = r.unsqueeze(1).numpy() * colormap.to_rgba(theta.numpy())
        colors = colors.clip(0, 1)

        colors[:, -1] = np.ones(colors.shape[0])

        return colors



class Sprites(ContinuousShiftingLoops):
    """2D sprites (circle / square / triangle) that all move with one shared velocity along a closed loop.

    Placement (as in CLEVR): positions uniform over the area of the group disk (radius r_norm - scale); a scene is
    accepted only if every sprite keeps >= vis_min (default 0.7) of its pixels visible after the drawing order,
    otherwise the whole scene is resampled (up to max_scene_tries). Since all sprites share one translation, the
    overlap is the same in every frame. Datasets generated with the earlier rule (radius ~ U(0, r_norm - scale) and
    an occlusion_ratio distance rule) are read and generated by velocity_extraction/data_old.py.
    """

    SHAPES = ['circle', 'square', 'triangle']

    def __init__(
        self,
        path, train,
        patch_size, random_walk_length=20, repeat_twice=True, separate_velocity=False,
        r_norm=0.4,
        scale_min=0.08, scale_max=0.12,
        max_shift=0.1,
        max_tries_num=800,
        obj_count_distribution={2: 0.20, 3: 0.20, 4: 0.20, 5: 0.20, 6: 0.20},
        bg_color=None,
        num_training=20e3, num_testing=5e3,
        data_to_ocl=False,
        input_channels=3, num_background_objects=1, max_num_objects=7,
        num_validation=0, split=None,
        vis_min=0.7, max_scene_tries=200, anti_aliasing=2,
        data_seed=None,
    ):
        super().__init__()
        assert patch_size[0] == patch_size[1]
        # data_seed (int): generate train -> valid -> test in ONE pass from np.random.seed(data_seed), so the splits come
        # from one random stream (reproducible, never sharing scenes) whichever split is requested first.
        # None: the earlier behaviour (each split generated on its own from the current global numpy state).
        self.data_seed = None if data_seed is None else int(data_seed)

        self.path = str(path)
        self.config_path = os.path.join(self.path, 'config.txt')
        self.train = train
        self.patch_size = patch_size

        self.random_walk_length = random_walk_length
        self.repeat_twice = repeat_twice
        self.total_path_length = 4*random_walk_length + 1 if repeat_twice else 2*random_walk_length + 1

        self.separate_velocity = separate_velocity
        self.vis_min, self.max_scene_tries = float(vis_min), int(max_scene_tries)

        self.r_norm = r_norm
        self.scale = (scale_min, scale_max)
        self.max_shift = max_shift
        self.max_tries_num = max_tries_num
        self.obj_counts = np.array(list(obj_count_distribution.keys()), dtype=int)
        obj_probs = np.array(list(obj_count_distribution.values()), dtype=float)
        self.obj_probs = obj_probs / obj_probs.sum()

        self.bg_color = bg_color
        self.anti_aliasing = int(anti_aliasing)   # RGB only (1 = none, the spriteworld default); GT masks never use it
        self.renderer = renderers.PILRenderer(
            image_size=patch_size,
            anti_aliasing=self.anti_aliasing,
            color_to_rgb=lambda c: (int(c[0]*255), int(c[1]*255), int(c[2]*255))
            )
        if bg_color is None:
            bg_color = (0, 0, 0)
        self.renderer._canvas_bg = Image.new('RGB', self.renderer._canvas_size, bg_color)
        self.mask_renderer = renderers.PILRenderer(
            image_size=patch_size,
            color_to_rgb=lambda c: (int(c[0]*255), int(c[1]*255), int(c[2]*255))
            )
        self.renderer._canvas_bg = Image.new('RGB', self.renderer._canvas_size, (0, 0, 0))

        self._init_splits(num_training, num_testing, num_validation, split, train)
        self.data_to_ocl = data_to_ocl
        self.name = 'sprites'
        self.identifier = 'sprites'
        self.input_channels = input_channels
        self.num_background_objects = num_background_objects
        self.max_num_objects = max_num_objects

        # Only rank 0 touches the on-disk cache (check / generate); the other ranks wait at the barriers, so
        # concurrent multi-process runs (DDP with accelerate launch) don't race on file writes.
        rank, world_size = self._dist_rank_and_world_size()
        if rank == 0:
            self._check_or_create_config()
        self._dist_barrier(world_size)

        start, num = self._split_range()
        self.seeds = torch.arange(start, start + num)
        if rank == 0 and self.data_seed is not None:
            self._generate_all_splits()
        elif rank == 0 and not os.path.exists(os.path.join(self.path, self.split, 'images_0.pt')):
            print(f"Generating new {self.split} data sequences of frames..")
            self.generate_dataset(num)
            print("Sequences of frames completely saved")
        self._dist_barrier(world_size)

    def _generate_all_splits(self):
        """data_seed mode: if no split exists yet, generate train, valid and test in this order from one seeded stream."""
        sizes = [(s, n) for s, n in (('train', self.num_training), ('valid', self.num_validation), ('test', self.num_testing)) if n > 0]
        have = [os.path.exists(os.path.join(self.path, s, 'images_0.pt')) for s, _ in sizes]
        if all(have):
            return
        assert not any(have), (f"{self.path}: only some splits exist ({dict(zip([s for s, _ in sizes], have))}); with data_seed "
                               "all splits must be generated together - delete the folder and regenerate")
        state, keep = np.random.get_state(), self.split
        np.random.seed(self.data_seed)
        try:
            for s, n in sizes:
                self.split = s
                print(f"Generating {s} ({n} sequences, data_seed {self.data_seed})..")
                self.generate_dataset(n)
        finally:
            self.split = keep
            np.random.set_state(state)
        print("All splits saved")

    def __repr__(self):
        config_str = ''
        config_str += '{}: {}\n'.format('patch size', self.patch_size)
        config_str += '{}: {}\n'.format('total_path_length', self.total_path_length)
        config_str += '{}: {}\n'.format('num training', self.num_training)
        if self.num_validation > 0:   # 2-way datasets keep their original config.txt
            config_str += '{}: {}\n'.format('num validation', self.num_validation)
        config_str += '{}: {}\n'.format('num testing', self.num_testing)
        config_str += '{}: {}\n'.format('vis_min', self.vis_min)
        if self.data_seed is not None:   # datasets generated without a seed keep their original config.txt
            config_str += '{}: {}\n'.format('data_seed', self.data_seed)
        return config_str

    def _render_masks(self, specs):
        """Full mask of each sprite alone and the label map after the drawing order (later sprites on top)."""
        full = [self.mask_renderer.render([sprite.Sprite(x=float(p[0]), y=float(p[1]), shape=sh, scale=float(s),
                                                         c0=1., c1=1., c2=1.)])[..., 0] > 0 for p, s, sh in specs]
        lab = self.mask_renderer.render([sprite.Sprite(x=float(p[0]), y=float(p[1]), shape=sh, scale=float(s),
                                                       c0=(j + 1)/255., c1=(j + 1)/255., c2=(j + 1)/255.)
                                         for j, (p, s, sh) in enumerate(specs)])[..., 0]
        return full, lab

    def sample_positions_visible(self, scales, shapes, circle_center, circle_radius):
        """Area-uniform positions in the disk, accepted if every sprite keeps >= vis_min of
        its own pixels visible; the whole scene is resampled otherwise. Returns [(pos, scale)] or None."""
        for _ in range(self.max_scene_tries):
            pos = [self.sample_in_disk(np.random, circle_center, circle_radius - s) for s in scales]
            full, lab = self._render_masks(list(zip(pos, scales, shapes)))
            if all((lab == j + 1).sum() >= self.vis_min * f.sum() for j, f in enumerate(full)):
                return list(zip(pos, scales))
        return None

    def generate_dataset(self, num_sets):
        index = 0
        while index < num_sets:
            num_objects = int(np.random.choice(self.obj_counts, p=self.obj_probs))
            num_closed_path = num_objects if self.separate_velocity else 1
            path_length = self.total_path_length

            frames = []
            sprites = [[] for _ in range(path_length)]
            masks = [[] for _ in range(path_length)]
            scales = np.sort(np.random.choice(np.linspace(*self.scale, num=10), num_objects, replace=False))[::-1]

            ok = True
            for i in range(num_closed_path):
                centers, vs = self.generate_closed_path(self.random_walk_length, self.r_norm, self.max_shift, repeat_twice=self.repeat_twice)
                start_center = centers[0].copy()

                sc = [scales[i]] if self.separate_velocity else list(scales)
                obj_shapes = [np.random.choice(self.SHAPES) for _ in sc]
                placed = self.sample_positions_visible(sc, obj_shapes, start_center, self.r_norm)
                if placed is None:
                    ok = False
                    break

                init_specs = []
                for k, (p0, s) in enumerate(placed):
                    init_specs.append({
                        "p0": p0.astype(float),
                        "scale": float(s),
                        "shape": obj_shapes[k],
                        "color": np.random.uniform(0.1, 0.9, size=3)
                    })

                for t in range(path_length):
                    delta = centers[t] - start_center
                    for j, s in enumerate(init_specs):
                        pos = s["p0"] + delta
                        sprites[t].append(
                            sprite.Sprite(
                                x=float(pos[0]), y=float(pos[1]),
                                shape=s["shape"], scale=s["scale"],
                                c0=float(s["color"][0]), c1=float(s["color"][1]), c2=float(s["color"][2])
                            )
                        )
                        if len(init_specs) > 1:
                            i = j
                        v = (i + 1) / 255.0
                        masks[t].append(
                            sprite.Sprite(
                                x=float(pos[0]), y=float(pos[1]),
                                shape=s["shape"], scale=s["scale"],
                                c0=v, c1=v, c2=v,
                            )
                        )
            if not ok:   # no visible placement found for this group: draw a new video
                continue

            for sprites_per_frame, masks_per_frame in zip(sprites, masks):
                rgb_rendered = self.renderer.render(sprites_per_frame)
                mask_rendered = self.mask_renderer.render(masks_per_frame)
                rgb = torch.from_numpy(rgb_rendered.copy()).permute(2, 0, 1) / 255.0
                m = torch.from_numpy(mask_rendered.copy()).permute(2, 0, 1).float()
                frames.append(torch.cat([rgb, m[0:1]], dim=0))   # 4C = RGB + mask

            image_seq = torch.stack(frames)              # (T, 3+1, 64, 64)
            v_seq = torch.from_numpy(vs).float()         # (T-1, 2)
            torch.save(image_seq, os.path.join(self.path, self.split, f'images_{index}.pt'))
            torch.save(v_seq, os.path.join(self.path, self.split, f'vs_{index}.pt'))
            index += 1


class Clevr(ContinuousShiftingLoops):
    """CLEVR scenario A-loop (clevr/gen_loop_scenario.py), generated with Blender and stored/loaded in the same
    format as Sprites.

    Stored: <path>/{train,test}/images_{i}.pt  uint8 (T, 4, H, W) = RGB + mask (object index 1..n, background 0)
            <path>/{train,test}/vs_{i}.pt      float32 (T-1, 2)  displacement shared by all objects (world displacement / world_scale,
                                               i.e. the same units as generate_closed_path, |v| <= max_shift)
            <path>/raw/{train,test}/seq_*      raw Blender output (png, meta.json); deleted after conversion if keep_raw=False
    __getitem__ returns the same as Sprites (RGB as 0~1 float, mask channel as integer indices in float).
    train is generated with seed and test with seed+1, so they do not overlap.
    """

    def __init__(
        self,
        path, train,
        patch_size,
        random_walk_length=10, repeat_twice=True,
        r_norm=0.44, max_shift=0.1, world_scale=5.0, max_tries_num=800,
        gap=1.5, in_frame=1.0, vis_min=0.3, vis_need=0.0,
        obj_count_distribution={2: 0.05, 3: 0.20, 4: 0.25, 5: 0.25, 6: 0.25},
        lens=0.0, spp=64, amodal=1, seed=0,
        blender='velocity_extraction/clevr/tools/blender-3.3.21-linux-x64/blender',
        gen_script='velocity_extraction/clevr/gen_loop_scenario.py',
        num_gen_procs=8, gpus=None, device='CUDA', keep_raw=True,
        num_training=1000, num_testing=200, num_validation=0, split=None,
        data_to_ocl=False,
        input_channels=3, num_background_objects=1, max_num_objects=7,
        **unused,
    ):
        assert patch_size[0] == patch_size[1]
        Dataset.__init__(self)

        self.path = str(path)
        self.config_path = os.path.join(self.path, 'config.txt')
        self.train = train
        self.patch_size = tuple(patch_size)

        self.random_walk_length = random_walk_length
        self.repeat_twice = repeat_twice
        self.total_path_length = 4*random_walk_length + 1 if repeat_twice else 2*random_walk_length + 1
        self.separate_velocity = False

        self.r_norm, self.max_shift, self.world_scale, self.max_tries_num = r_norm, max_shift, world_scale, max_tries_num
        # placement disc radius is r_norm·world_scale (computed in gen_loop_scenario.py)
        self.gap, self.in_frame, self.vis_min, self.vis_need = gap, in_frame, vis_min, vis_need
        self.obj_count_distribution = {int(k): float(v) for k, v in dict(obj_count_distribution).items()}
        self.lens, self.spp, self.amodal, self.seed = lens, spp, amodal, seed
        self.blender, self.gen_script = blender, gen_script
        self.num_gen_procs, self.gpus, self.device, self.keep_raw = num_gen_procs, gpus, device, keep_raw

        self.num_training = int(num_training)
        self.num_testing = int(num_testing)
        # num_validation > 0: train/valid/test 3-way split (adds a valid/ folder). 0: the old train/test 2-way split
        self.num_validation = int(num_validation or 0)
        self.split = split or ('train' if train else 'test')
        assert self.split in ('train', 'valid', 'test'), self.split
        assert self.split != 'valid' or self.num_validation > 0, 'the valid split only exists when num_validation > 0'

        self.data_to_ocl = data_to_ocl
        self.name = 'clevr'
        self.identifier = 'clevr'
        self.input_channels = input_channels
        self.num_background_objects = num_background_objects
        self.max_num_objects = max_num_objects

        split = self.split
        num = {'train': self.num_training, 'valid': self.num_validation, 'test': self.num_testing}[split]
        self.seeds = torch.arange(num)
        done_flag = os.path.join(self.path, split, '.complete')
        last_file = os.path.join(self.path, split, f'images_{num - 1}.pt')

        rank, world_size = self._dist_rank_and_world_size()
        if rank == 0:
            self.create_dirs()
            if os.path.isfile(self.config_path):
                _check_dataset_config(self.config_path, repr(self))
            else:
                self.create_config()
            # if the data is incomplete, delete the old completion file before the barrier so other ranks do not move on first
            if not os.path.exists(last_file) and os.path.exists(done_flag):
                os.remove(done_flag)
        self._dist_barrier(world_size)

        if rank == 0:
            if not os.path.exists(last_file):
                print(f"Generating new {split}ing CLEVR A-loop sequences with Blender..")
                self.generate_dataset(num)
                print("Sequences of frames completely saved")
            open(done_flag, 'w').close()
        else:
            # generation can take over an hour, so an NCCL barrier (default 30 min) would time out;
            # wait by polling for rank 0's completion file instead (if rank 0 dies, the launcher terminates the rest)
            import time
            while not os.path.exists(done_flag):
                time.sleep(10)
        self._dist_barrier(world_size)

    def __repr__(self):
        keys = ['patch_size', 'total_path_length', 'num_training', 'num_testing', 'random_walk_length', 'repeat_twice',
                'r_norm', 'max_shift', 'world_scale', 'max_tries_num', 'gap', 'in_frame', 'vis_min', 'vis_need',
                'obj_count_distribution', 'lens', 'spp', 'seed']
        if self.num_validation > 0:   # added only for 3-way splits so config.txt of 2-way datasets stays identical
            keys.insert(keys.index('num_testing'), 'num_validation')
        return ''.join(f'{k}: {getattr(self, k)}\n' for k in keys)

    def _gen_args(self):
        counts = ','.join(f'{k}:{v}' for k, v in self.obj_count_distribution.items())
        return ['--size', str(self.patch_size[0]), '--lens', str(self.lens), '--spp', str(self.spp),
                '--amodal', str(int(self.amodal)), '--device', self.device,
                '--walk_len', str(self.random_walk_length), '--repeat_twice', str(int(self.repeat_twice)),
                '--r_norm', str(self.r_norm), '--max_shift', str(self.max_shift), '--world_scale', str(self.world_scale),
                '--max_tries', str(self.max_tries_num), '--gap', str(self.gap),
                '--in_frame', str(self.in_frame), '--vis_min', str(self.vis_min), '--vis_need', str(self.vis_need),
                '--counts', counts]

    def _run_blender(self, out, seed, start, num):
        """Generate sequences [start, start+num) split over num_gen_procs Blender processes"""
        import subprocess
        # gpus are indices among the visible GPUs; map them to physical GPU ids if the parent sets CUDA_VISIBLE_DEVICES
        visible = [g for g in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if g.strip()]
        gpus = list(self.gpus) if self.gpus is not None else list(range(max(torch.cuda.device_count(), 1)))
        if visible:
            gpus = [visible[int(g)] for g in gpus]
        nproc = max(1, min(int(self.num_gen_procs), num))
        chunks = np.array_split(np.arange(start, start + num), nproc)
        os.makedirs(os.path.join(out, 'logs'), exist_ok=True)
        procs = []
        for p, c in enumerate(chunks):
            if len(c) == 0:
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus[p % len(gpus)]))
            cmd = [self.blender, '-b', '-P', self.gen_script, '--', '--out', out, '--seed', str(seed),
                   '--start', str(int(c[0])), '--num', str(len(c))] + self._gen_args()
            log = open(os.path.join(out, 'logs', f'gen_{int(c[0])}.log'), 'w')
            procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        try:
            for pr, log in procs:
                pr.wait()   # Blender may segfault on exit after @@DONE (harmless); success is checked via meta.json
        finally:
            # on interruption/error, all remaining Blender processes must be cleaned up so no png reappears after raw is deleted
            for pr, log in procs:
                if pr.poll() is None:
                    pr.kill()
                pr.wait()
                log.close()

    @staticmethod
    def _done_seqs(out):
        if not os.path.isdir(out):
            return []
        return sorted(d for d in os.listdir(out)
                      if d.startswith('seq_') and os.path.isfile(os.path.join(out, d, 'meta.json')))

    # with a 3-way split, test uses the same seed as valid (seed+1) but sequence numbers from TEST_SI_START, so they do not overlap
    TEST_SI_START = 10000

    def _split_seed_and_start(self, split):
        if split == 'train':
            return self.seed, 0
        if split == 'test' and self.num_validation > 0:
            return self.seed + 1, self.TEST_SI_START
        return self.seed + 1, 0   # test of a 2-way split, valid of a 3-way split

    def generate_dataset(self, num_sets):
        split = self.split
        out = os.path.join(self.path, 'raw', split)
        seed, si_start = self._split_seed_and_start(split)
        try:
            self._generate_and_convert(out, split, num_sets, seed, si_start)
        finally:
            # keep_raw=False: raw is deleted on success, failure and interruption (Ctrl+C) alike
            if not self.keep_raw:
                shutil.rmtree(out, ignore_errors=True)

    def _generate_and_convert(self, out, split, num_sets, seed, si_start=0, index_offset=0):
        """Make num_sets Blender sequences starting at sequence number si_start and save them as {split}/images_{index_offset + i}.pt.
        index_offset > 0 appends after existing data (scripts/extend_clevr_dataset.py)"""
        import json

        # sequences skipped because no valid placement was found (@@SKIP) are replaced by later sequence numbers
        nxt = si_start
        for _ in range(10):
            have = len(self._done_seqs(out))
            if have >= num_sets:
                break
            nxt = max(nxt, si_start + have)
            missing = num_sets - have
            self._run_blender(out, seed, nxt, missing)
            nxt += missing
        seqs = self._done_seqs(out)[:num_sets]
        assert len(seqs) == num_sets, f'{out}: {len(seqs)}/{num_sets} sequences generated (see {out}/logs)'

        T = self.total_path_length
        for index, s in enumerate(seqs):
            d = os.path.join(out, s)
            with open(os.path.join(d, 'meta.json')) as f:
                meta = json.load(f)
            frames = []
            for t in range(1, T + 1):
                rgb = np.array(Image.open(os.path.join(d, f'rgb_{t:04d}.png')).convert('RGB'))
                m = np.array(Image.open(os.path.join(d, f'mask_{t:04d}.png')))
                if m.ndim == 3:
                    m = m[..., 0]
                frames.append(np.concatenate([rgb, m[..., None]], axis=-1))
            images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()          # uint8 (T, 4, H, W)
            vs = torch.tensor(meta['trajectory']['velocity_xy'], dtype=torch.float32) / self.world_scale  # (T-1, 2)
            assert images.shape[0] == T and vs.shape == (T - 1, 2), (d, images.shape, vs.shape)
            torch.save(images, os.path.join(self.path, split, f'images_{index_offset + index}.pt'))
            torch.save(vs, os.path.join(self.path, split, f'vs_{index_offset + index}.pt'))
            if not self.keep_raw:
                shutil.rmtree(d, ignore_errors=True)   # delete each sequence as soon as it is converted
