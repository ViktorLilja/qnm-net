import torch

def train_epoch(dataloader, model, loss_fn, optimizer, gradient_clip_value=None, print_progress=True):
    size = len(dataloader.dataset)

    # Determine which device model is on
    device = next(model.parameters()).device

    # Set the model to training mode - important for batch normalization and dropout layers
    model.train()

    cumulative_loss   = 0
    processed_batches = 0
    for i_batch, (design, frequency, S_true) in enumerate(dataloader):
        design    = design.to(device)
        frequency = frequency.to(device)
        S_true    = S_true.to(device)

        # Set gradients to zero
        optimizer.zero_grad(set_to_none=True)

        # Compute prediction and loss
        S_pred = model(design, 2 * torch.pi * frequency)
        loss   = loss_fn(S_pred, S_true)

        # Backpropagation
        loss.backward()

        # Gradient clipping
        if not (gradient_clip_value == None):
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_value)

        # Update parameters
        optimizer.step()
        
        loss_val = loss.item()
        cumulative_loss   += loss_val
        processed_batches += 1

        # Display loss
        if print_progress:
            processed_samples = processed_batches * dataloader.batch_size
            if i_batch % 10 == 0: print(f"loss: {loss_val:>10.5f}  [{processed_samples:>5d}/{size:>5d}]\r", end="")

    return cumulative_loss / processed_batches



def test_epoch(dataloader, model, loss_fn, max_batches=None):

    # Determine which device model is on
    device = next(model.parameters()).device

    test_loss = 0

    model.eval()
    with torch.no_grad():
        
        num_batches = 0
        for design, frequency, S_true in dataloader:
            design    = design.to(device)
            frequency = frequency.to(device)
            S_true    = S_true.to(device)

            S_pred = model(design, 2 * torch.pi * frequency)

            test_loss += loss_fn(S_pred, S_true).item()

            num_batches += 1

            if not max_batches == None:
                if num_batches == max_batches: break

    test_loss /= num_batches

    return test_loss


