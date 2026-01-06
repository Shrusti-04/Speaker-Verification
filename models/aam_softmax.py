"""
AAM-Softmax (Additive Angular Margin Softmax) Loss
Also known as ArcFace loss

Based on: https://arxiv.org/abs/1801.07698
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class AAMSoftmaxLoss(nn.Module):
    """
    Additive Angular Margin Softmax Loss for speaker verification
    
    Args:
        n_classes: Number of speakers in training set
        embedding_dim: Dimension of speaker embeddings
        margin: Angular margin penalty (m in the paper)
        scale: Scaling factor (s in the paper)
    """
    
    def __init__(self, n_classes, embedding_dim=192, margin=0.2, scale=30):
        super().__init__()
        
        self.n_classes = n_classes
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.scale = scale
        
        # Learnable weight matrix: [n_classes, embedding_dim]
        self.weight = nn.Parameter(torch.FloatTensor(n_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        
        # Cross-entropy loss
        self.ce = nn.CrossEntropyLoss()
        
        # Cosine margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)  # Threshold
        self.mm = math.sin(math.pi - margin) * margin
    
    def forward(self, embeddings, labels):
        """
        Args:
            embeddings: Speaker embeddings [B, embedding_dim]
            labels: Speaker labels [B]
        
        Returns:
            loss: AAM-Softmax loss
        """
        # Normalize embeddings and weights
        embeddings = F.normalize(embeddings, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)
        
        # Compute cosine similarity: [B, n_classes]
        cosine = F.linear(embeddings, weight)
        
        # Compute sine from cosine
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        
        # cos(θ + m) = cos(θ)cos(m) - sin(θ)sin(m)
        phi = cosine * self.cos_m - sine * self.sin_m
        
        # Apply the angular margin only to the ground truth class
        # For numerical stability, use a threshold
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        
        # Create one-hot encoded labels
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1)
        
        # Apply margin only to ground truth
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        
        # Scale the output
        output = output * self.scale
        
        # Compute cross-entropy loss
        loss = self.ce(output, labels)
        
        return loss
    
    def predict(self, embeddings):
        """
        Predict speaker labels (used during inference)
        
        Args:
            embeddings: Speaker embeddings [B, embedding_dim]
        
        Returns:
            predictions: Predicted speaker labels [B]
            scores: Similarity scores [B, n_classes]
        """
        embeddings = F.normalize(embeddings, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)
        
        # Cosine similarity
        scores = F.linear(embeddings, weight) * self.scale
        predictions = torch.argmax(scores, dim=1)
        
        return predictions, scores


if __name__ == "__main__":
    # Test AAM-Softmax loss
    n_classes = 250
    embedding_dim = 192
    batch_size = 32
    
    loss_fn = AAMSoftmaxLoss(
        n_classes=n_classes,
        embedding_dim=embedding_dim,
        margin=0.2,
        scale=30
    )
    
    # Test forward pass
    embeddings = torch.randn(batch_size, embedding_dim)
    labels = torch.randint(0, n_classes, (batch_size,))
    
    loss = loss_fn(embeddings, labels)
    print(f"Loss: {loss.item():.4f}")
    
    # Test prediction
    predictions, scores = loss_fn.predict(embeddings)
    print(f"Predictions shape: {predictions.shape}")
    print(f"Scores shape: {scores.shape}")
    
    print("✓ AAM-Softmax test passed!")
