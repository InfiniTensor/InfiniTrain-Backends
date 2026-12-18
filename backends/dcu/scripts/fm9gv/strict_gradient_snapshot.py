import hashlib
import json
from pathlib import Path


def canonical_tensors(named_parameters, gradients=False):
    for original_name, parameter in named_parameters:
        value = parameter.grad if gradients else parameter.detach()
        name = original_name.replace("vpm.encoder.layers.", "vpm.encoder.")
        if name.startswith("resampler.attn.in_proj_"):
            suffix = name.rsplit("_", 1)[1]
            chunks = (None, None, None) if value is None else value.chunk(3, dim=0)
            for projection, chunk in zip(("q_proj", "k_proj", "v_proj"), chunks):
                shape = list(parameter.shape)
                shape[0] //= 3
                yield f"resampler.{projection}.{suffix}", chunk, shape, original_name
            continue
        if name == "vpm.embeddings.patch_embedding.weight":
            shape = [parameter.shape[0], parameter.numel() // parameter.shape[0]]
            value = None if value is None else value.reshape(shape)
        elif name == "resampler.proj":
            name = "resampler.proj.weight"
            shape = [parameter.shape[1], parameter.shape[0]]
            value = None if value is None else value.t()
        else:
            shape = list(parameter.shape)
            name = name.replace("resampler.attn.out_proj.", "resampler.attn_out_proj.")
            name = name.replace("resampler.out_mlp.0.", "resampler.out_mlp_fc1.")
            name = name.replace("resampler.out_mlp.2.", "resampler.out_mlp_fc2.")
        yield name, value, shape, original_name


class GradientSnapshot:
    def __init__(
        self, directory, named_parameters, *, rank, world_size, dtype, input_files
    ):
        self.directory = Path(directory) / f"rank{rank}"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.named_parameters = named_parameters
        self.manifest = {
            "schema_version": 1,
            "stage": "before_clip",
            "optimizer_step": 0,
            "dtype": dtype,
            "rank": rank,
            "world_size": world_size,
            "reduction": "mean",
            "loss_reduction": "global_valid_token_mean",
            "input_files": {
                key: str(value)
                for key, value in input_files.items()
                if value is not None
            },
            "parameters": [],
        }
        (self.directory / "manifest.json").unlink(missing_ok=True)
        for index, (name, value, shape, original_name) in enumerate(
            canonical_tensors(named_parameters)
        ):
            filename = f"{index:05d}.initial.bin"
            value.detach().cpu().float().contiguous().numpy().tofile(
                self.directory / filename
            )
            self.manifest["parameters"].append(
                {
                    "name": name,
                    "original_name": original_name,
                    "shape": shape,
                    "requires_grad": True,
                    "initial_file": filename,
                    "gradient_file": None,
                }
            )

    def write_gradients(
        self, *, step, loss, local_loss, local_valid_tokens, global_valid_tokens
    ):
        if step != 0:
            raise ValueError(
                "strict snapshots require first backward, before any optimizer update"
            )
        for entry, (name, value, shape, _original) in zip(
            self.manifest["parameters"],
            canonical_tensors(self.named_parameters, gradients=True),
        ):
            if name != entry["name"] or shape != entry["shape"]:
                raise RuntimeError(
                    "parameter inventory changed between initialization and backward"
                )
            if value is not None:
                filename = entry["initial_file"].replace("initial", "gradient")
                value.detach().cpu().float().contiguous().numpy().tofile(
                    self.directory / filename
                )
                entry["gradient_file"] = filename
        self.manifest["loss"] = float(loss)
        self.manifest["local_loss"] = float(local_loss)
        self.manifest["local_valid_tokens"] = int(local_valid_tokens)
        self.manifest["global_valid_tokens"] = int(global_valid_tokens)
        self.manifest["input_sha256"] = {}
        for name, filename in self.manifest["input_files"].items():
            digest = hashlib.sha256()
            with Path(filename).open("rb") as source:
                for chunk in iter(lambda: source.read(1 << 20), b""):
                    digest.update(chunk)
            self.manifest["input_sha256"][name] = digest.hexdigest()
        (self.directory / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2) + "\n"
        )
