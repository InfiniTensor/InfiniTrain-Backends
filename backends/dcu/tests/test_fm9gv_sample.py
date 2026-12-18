from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile


def main(binary):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as folder:
        sample = Path(folder) / "sample.bin"
        header = struct.pack("<8s4q", b"FM9MM001", 1, 2, 2, 1)
        tokens = struct.pack("<4q", 1, 2, 2, -100)
        for payload, message in (
            (
                struct.pack("<8s4q", b"FM9MM001", 65536, 65537, 1, 1),
                "tensor size limit",
            ),
            (header + tokens, "Invalid multimodal sample size"),
            (
                header + tokens + struct.pack("<2q2f", -1, 1, 0, 0),
                "Negative image index",
            ),
            (
                header + tokens + struct.pack("<2q2f", 0, 2, 0, 0),
                "Image index outside sequence",
            ),
            (
                header + tokens + struct.pack("<2q2f", 1, 1, 0, 0),
                "Duplicate image index",
            ),
        ):
            sample.write_bytes(payload)
            result = subprocess.run(
                [binary, f"--sample_bin={sample}", f"--fm9gv_filepath={folder}/unused"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if not result.returncode or message not in result.stderr:
                raise RuntimeError(f"Expected {message!r}, got {result.stderr}")
            print(f"Rejected as expected: {message}")


if __name__ == "__main__":
    main(sys.argv[1])
