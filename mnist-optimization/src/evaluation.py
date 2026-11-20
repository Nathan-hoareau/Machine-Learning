import time
import torch

def evaluate_model(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return (correct / total), (total_loss / total)

def measure_inference(model, test_loader, device, num_runs=100):
    model.eval()

    images, _ = next(iter(test_loader))
    images = images.to(device)

    with torch.no_grad():
        for _ in range(20):
            model(images)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.no_grad():
        for _ in range(num_runs):
            model(images)

    if device.type == "cuda":
        torch.cuda.synchronize()

    total_time = time.perf_counter() - start_time

    batch_latency_ms = total_time / num_runs * 1000
    images_latency_ms = batch_latency_ms / images.size(0)

    return batch_latency_ms, images_latency_ms
