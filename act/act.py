"""Reconstructed ACT training launcher and offline checkpoint runner. No robot I/O."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

def inspect_data(root, skill):
    info = json.loads((root / "meta/info.json").read_text())
    features = info["features"]
    size = 12 if skill == "flip" else 6
    for key in ("observation.state", "action"):
        if features[key]["shape"] != [size]:
            raise ValueError(f"{key} must have {size} values for {skill}")
    cameras = [k for k in features if k.startswith("observation.images.")]
    if not cameras or info["total_episodes"] < 1:
        raise ValueError("Expected camera observations and at least one episode")
    print(skill, info["total_episodes"], "episodes", info["fps"], "fps", cameras)
    return features

def infer(args, features):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.factory import make_pre_post_processors
    checkpoint = str(args.checkpoint.resolve())
    cfg = ACTConfig.from_pretrained(checkpoint)
    cfg.device = args.device
    cfg.pretrained_backbone_weights = None
    for key, spec in {**cfg.input_features, **cfg.output_features}.items():
        if key not in features:
            raise ValueError(f"Missing feature: {key}")
        if key in ("observation.state", "action") and list(spec.shape) != features[key]["shape"]:
            raise ValueError(f"Shape mismatch: {key}")
    policy = ACTPolicy.from_pretrained(checkpoint, config=cfg).eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor":{"device":args.device}})
    data = LeRobotDataset(args.repo_id, root=args.root)
    episode = None
    with torch.inference_mode():
        for i in range(min(args.frames, len(data))):
            sample = data[i]
            current = int(sample["episode_index"])
            if current != episode:
                policy.reset()
                episode = current
            obs = {k:sample[k].unsqueeze(0) for k in cfg.input_features}
            action = post(policy.select_action(pre(obs))).detach().cpu().reshape(-1)
            if action.numel()!=features["action"]["shape"][0] or not torch.isfinite(action).all():
                raise ValueError("Invalid action")
            print(json.dumps({"frame":i,"episode":episode,"prediction":action.tolist()}))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check","train","infer"])
    p.add_argument("skill", choices=["push","flip","out"])
    p.add_argument("root", type=Path)
    p.add_argument("--repo-id")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--steps",type=int,default=10000)
    p.add_argument("--frames",type=int,default=30)
    p.add_argument("--output",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--run",action="store_true",help="Execute training instead of previewing")
    a=p.parse_args()
    if min(a.steps,a.frames)<1:
        p.error("Counts must be positive")
    a.root=a.root.resolve()
    a.repo_id=a.repo_id or "local/"+a.root.name
    features=inspect_data(a.root,a.skill)
    if a.mode=="check":
        return
    if a.mode=="infer":
        if not a.checkpoint or not (a.checkpoint/"config.json").is_file():
            p.error("Supply the pretrained_model directory")
        return infer(a,features)
    out=(a.output or Path("outputs")/a.skill).resolve()
    cmd=["lerobot-train","--policy.type=act","--policy.push_to_hub=false",
         "--wandb.enable=false","--policy.device="+a.device,"--dataset.repo_id="+a.repo_id,
         f"--dataset.root={a.root}",f"--output_dir={out}",f"--steps={a.steps}",
         "--batch_size=4","--policy.optimizer_lr=0.00001",f"--save_freq={min(5000,a.steps)}"]
    print(shlex.join(cmd))
    if a.run:
        if out.exists():
            p.error("Choose a fresh output directory")
        subprocess.run(cmd,check=True)

if __name__=="__main__":
    main()
