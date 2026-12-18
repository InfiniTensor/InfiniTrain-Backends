#!/usr/bin/env python3
DESCRIPTION = (
    """Compare Hugging Face LLaMA 3 loss with InfiniTrain on the same first batch."""
)

from hf_loss_common import compare

if __name__ == "__main__":
    raise SystemExit(compare(DESCRIPTION, "llama"))
