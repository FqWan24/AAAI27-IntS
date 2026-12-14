"""First-task CLIP adaptation, prototype construction and incremental evaluation."""

from collections.abc import Iterator

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import ClassSubset, Protocol
from .head import IntS2


def adapt(model, tokenizer, loader, names, template, epochs, lr, device):
    """Fine-tune both encoders on paired samples from the first task only."""
    if not epochs:
        return
    model.train().requires_grad_(True)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for epoch in range(epochs):
        total_loss = 0.0
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            prompts = [template.format(names[i]) for i in labels.tolist()]
            text = model.encode_text(tokenizer(prompts).to(device))
            image = model.encode_image(images.to(device))
            x, y = F.normalize(image, dim=1), F.normalize(text, dim=1)

            # The reference loss uses the raw learned logit_scale in both directions.
            target = torch.arange(len(x), device=device)
            image_loss = F.cross_entropy((model.logit_scale * x) @ y.T, target)
            text_loss = F.cross_entropy((model.logit_scale * y) @ x.T, target)
            loss = (image_loss + text_loss) / 2
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        print(f"Adaptation {epoch + 1}/{epochs} | loss {total_loss / len(loader):.4f}", flush=True)
    optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def text_prototypes(model, tokenizer, names: list[str], templates: list[str], device) -> Tensor:
    """Average normalized prompt embeddings and normalize each class prototype."""
    prototypes = []
    for name in names:
        tokens = tokenizer([template.format(name) for template in templates])
        features = F.normalize(model.encode_text(tokens.to(device)), dim=1)
        prototypes.append(F.normalize(features.mean(0), dim=0))
    return torch.stack(prototypes)


def feature_batches(model, loader, device) -> Iterator[tuple[Tensor, Tensor]]:
    for images, targets in loader:
        with torch.no_grad():
            features = F.normalize(model.encode_image(images.to(device)), dim=1)
        yield features, targets


@torch.no_grad()
def evaluate(model, head, loader, mode: str) -> float:
    correct = 0
    for images, targets in loader:
        features = model.encode_image(images.to(head.device))
        scores = head.scores(features, mode)
        # Keep the original top-k tie breaking and two-decimal stage accuracy.
        pred = scores.topk(min(5, scores.shape[1]), dim=1).indices[:, 0]
        correct += (pred.cpu() == targets).sum().item()
    return float(np.round(100 * correct / len(loader.dataset), 2))


def run(
    model,
    tokenizer,
    head: IntS2,
    protocol: Protocol,
    train,
    test,
    labels: list[str],
    templates: list[str],
    order: list[int],
    *,
    epochs: int,
    lr: float,
    cca_batch_size: int,
    workers: int,
    mode: str,
) -> Iterator[dict]:
    """Yield cumulative top-1 metrics after each disjoint training task."""
    device = head.device
    names = [labels[i] for i in order]
    model.to(device)
    seen_text = []
    accuracies = []
    start = 0
    for task, end in enumerate(protocol.boundaries(len(order)), start=1):
        current = ClassSubset(train, order, start, end)
        observed = ClassSubset(test, order, 0, end)
        if task == 1:
            first = DataLoader(
                current, batch_size=protocol.batch_size, shuffle=True, num_workers=workers
            )
            adapt(model, tokenizer, first, names[:end], templates[0], epochs, lr, device)
            model.eval().requires_grad_(False)

        # The encoders are now fixed, so previous text embeddings can be reused.
        seen_text.append(text_prototypes(model, tokenizer, names[start:end], templates, device))
        batches = DataLoader(current, batch_size=cca_batch_size, shuffle=True, num_workers=workers)
        head.fit_task(feature_batches(model, batches, device), torch.cat(seen_text))

        loader = DataLoader(observed, batch_size=cca_batch_size, shuffle=False, num_workers=workers)
        acc = evaluate(model, head, loader, mode)
        accuracies.append(acc)
        yield {
            "task": task,
            "seen_classes": end,
            "top1": acc,
            "avg": sum(accuracies) / len(accuracies),
        }
        start = end
