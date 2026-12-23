"""Export the SMPL actor from a trusted G1 InstantTrack training checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from instanttrack import networks
from instanttrack.networks import Policy


@torch.inference_mode()
def export(checkpoint, output):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = state["args"]
    if args["robot"] not in {"g1", "g1_edu_zero"} or args["goal_type"] != "smpl":
        raise ValueError("Expected a G1 full-body SMPL checkpoint")
    policy = Policy(
        99, 390, 29, hist=args["hist"], z_dim=args["latent_dim"],
        enc_hidden=tuple(map(int, args["enc_hidden"].split(","))),
        dec_hidden=tuple(map(int, args["dec_hidden"].split(","))), smpl=True,
    ).eval()
    policy.load_state_dict(state["pi"], strict=True)
    networks.AMP_DTYPE = None
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(41952)
    examples = [
        (torch.randn(1, 10, 99, generator=generator), torch.randn(1, 390, generator=generator))
        for _ in range(16)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_suffix(".tmp.onnx")
    torch.onnx.export(policy, examples[0], str(staged), input_names=["obs_history", "human_goal"],
                      output_names=["actions"], opset_version=18, dynamo=False)
    onnx.checker.check_model(str(staged))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(staged), sess_options=opts, providers=["CPUExecutionProvider"])
    worst = 0.
    for obs, goal in examples:
        expected = policy(obs, goal).numpy()
        actual, = session.run(["actions"], {"obs_history": obs.numpy(), "human_goal": goal.numpy()})
        if not np.isfinite(actual).all():
            raise ValueError("ONNX produced nonfinite actions")
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        worst = max(worst, float(np.abs(actual - expected).max()))
    staged.replace(output)
    print(f"G1 update {state['iteration']}, 16 CPU parity checks, max action difference {worst:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    export(options.checkpoint, options.output)
