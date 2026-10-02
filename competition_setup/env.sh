#!/usr/bin/env bash
# Source this file for the existing competition Python and CUDA/cuDNN libraries.
export PATH="/opt/conda/envs/conda_env/bin:$PATH"
case ":${LD_LIBRARY_PATH:-}:" in
  *:/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:*) ;;
  *) export LD_LIBRARY_PATH="/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac
