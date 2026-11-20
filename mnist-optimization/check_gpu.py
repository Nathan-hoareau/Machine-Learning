
import torch

def check_gpu():
    print("========== ENVIRONMENT CHECK ==========")

    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("CUDA version:", torch.version.cuda)
        print("GPU name:", torch.cuda.get_device_name(0))

        # Test a simple GPU computation
        x = torch.rand(1000, 1000, device="cuda")
        y = torch.rand(1000, 1000, device="cuda")

        result = torch.matmul(x, y)

        print("GPU computation successful!")
        print("Result shape:", result.shape)

    else:
        print("WARNING: CUDA is not available.")
        print("The project will use the CPU.")


if __name__ == "__main__":
    check_gpu()
