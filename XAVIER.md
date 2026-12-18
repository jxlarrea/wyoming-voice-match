# Jetson Xavier NX on JetPack 5

This ARM64 image uses NVIDIA PyTorch with CUDA 11.4. Build from the repository root on the Jetson or a Buildx host configured for ARM64.

```sh
docker buildx build --platform linux/arm64 --load -f Dockerfile.xavier-nx -t wyoming-voice-match:xavier .
docker run --rm --runtime nvidia --network host -v voice-match-data:/data \
  -e UPSTREAM_URI=tcp://127.0.0.1:10300 wyoming-voice-match:xavier
```

Set UPSTREAM_URI to your Whisper endpoint. The example assumes Whisper runs on the same host. Confirm the verifier finishes loading on CUDA and check a spoken request against an enrolled voice.

The image pins packages for Python 3.8 and patches SpeechBrain for single-process inference because the JetPack 5 PyTorch build lacks torch.distributed.ReduceOp. The patch does not support distributed training.

Voice Match and Whisper share physical memory on Xavier. Before forwarding audio, the CUDA handler releases unused cached memory when it exceeds 128 MiB. Active model allocations remain in use.
