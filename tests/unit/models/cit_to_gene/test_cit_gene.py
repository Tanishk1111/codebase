"""
Tests for CITGenePredictor model (Gene prediction head with CIT backbone).
"""
import pytest
import torch
import torch.nn as nn

from spatx_core.models.cit_to_gene.CiTGene import CITGenePredictor, GeneTransformerHead
from spatx_core.models.cit_to_gene.CiT_Net_T import CIT


class TestGeneTransformerHead:
    """Test GeneTransformerHead implementation."""
    
    def test_init_default(self, device):
        """Test GeneTransformerHead initialization with default parameters."""
        num_genes = 100
        embed_dim = 768
        
        head = GeneTransformerHead(num_genes, embed_dim)
        
        assert head.num_genes == num_genes
        assert head.embed_dim == embed_dim
        assert head.num_heads == 8  # Default
        assert isinstance(head.gene_queries, nn.Parameter)
        assert head.gene_queries.shape == (1, num_genes, embed_dim)
        assert isinstance(head.multihead_attn, nn.MultiheadAttention)
        assert isinstance(head.layer_norm, nn.LayerNorm)
        assert isinstance(head.gene_mlp, nn.Sequential)
    
    def test_init_custom(self, device):
        """Test GeneTransformerHead initialization with custom parameters."""
        num_genes = 50
        embed_dim = 384
        num_heads = 6
        
        head = GeneTransformerHead(num_genes, embed_dim, num_heads=num_heads)
        
        assert head.num_genes == num_genes
        assert head.embed_dim == embed_dim
        assert head.num_heads == num_heads
        assert head.gene_queries.shape == (1, num_genes, embed_dim)
    
    def test_forward(self, device):
        """Test GeneTransformerHead forward pass."""
        batch_size = 2
        num_patches = 196  # 14x14 patches
        embed_dim = 768
        num_genes = 100
        
        head = GeneTransformerHead(num_genes, embed_dim)
        head.to(device)
        
        # Spatial features from transformer backbone
        spatial_features = torch.randn(batch_size, num_patches, embed_dim, device=device)
        output = head(spatial_features)
        
        assert output.shape == (batch_size, num_genes)
        assert torch.isfinite(output).all()
    
    def test_forward_different_sizes(self, device):
        """Test GeneTransformerHead with different input sizes."""
        embed_dim = 384
        num_genes = 200
        head = GeneTransformerHead(num_genes, embed_dim, num_heads=6)
        head.to(device)
        
        # Test different numbers of spatial patches
        for num_patches in [49, 196, 784]:  # 7x7, 14x14, 28x28
            spatial_features = torch.randn(1, num_patches, embed_dim, device=device)
            output = head(spatial_features)
            
            assert output.shape == (1, num_genes)
            assert torch.isfinite(output).all()
    
    def test_cross_attention_mechanism(self, device):
        """Test that cross-attention mechanism works correctly."""
        batch_size = 1
        num_patches = 49
        embed_dim = 384
        num_genes = 10
        
        head = GeneTransformerHead(num_genes, embed_dim, num_heads=6)
        head.to(device)
        
        # Create spatial features with distinct patterns
        spatial_features = torch.randn(batch_size, num_patches, embed_dim, device=device)
        
        # Forward pass
        output = head(spatial_features)
        
        assert output.shape == (batch_size, num_genes)
        
        # Check that output changes with different spatial features
        spatial_features2 = torch.randn(batch_size, num_patches, embed_dim, device=device)
        output2 = head(spatial_features2)
        
        # Outputs should be different for different inputs
        assert not torch.allclose(output, output2, rtol=1e-3)
    
    def test_gradient_computation(self, device):
        """Test gradient computation through GeneTransformerHead."""
        num_genes = 50
        embed_dim = 384
        head = GeneTransformerHead(num_genes, embed_dim)
        head.to(device)
        
        spatial_features = torch.randn(2, 196, embed_dim, device=device, requires_grad=True)
        output = head(spatial_features)
        loss = output.sum()
        
        loss.backward()
        
        # Check input gradients
        assert spatial_features.grad is not None
        assert torch.isfinite(spatial_features.grad).all()
        
        # Check parameter gradients
        for name, param in head.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
    
    def test_gene_queries_learnable(self, device):
        """Test that gene queries are learnable parameters."""
        num_genes = 20
        embed_dim = 192
        head = GeneTransformerHead(num_genes, embed_dim)
        head.to(device)
        
        # Gene queries should require gradients
        assert head.gene_queries.requires_grad
        
        # Test that they get gradients during training
        spatial_features = torch.randn(1, 49, embed_dim, device=device)
        output = head(spatial_features)
        loss = output.sum()
        loss.backward()
        
        assert head.gene_queries.grad is not None
        assert torch.isfinite(head.gene_queries.grad).all()


class TestCITGenePredictor:
    """Test CITGenePredictor implementation."""
    
    def test_init(self, device, dummy123_gene_ids):
        """Test CITGenePredictor initialization."""
        num_genes = len(dummy123_gene_ids)
        backbone = CIT(img_size=224, embed_dim=96)
        model = CITGenePredictor(backbone, num_genes)
        
        assert isinstance(model.cit, CIT)
        assert isinstance(model.head, GeneTransformerHead)
        assert model.head.query_embed.shape[0] == num_genes
        
    def test_forward(self, device, dummy123_gene_ids):
        """Test forward pass with correct input dimensions."""
        num_genes = len(dummy123_gene_ids)
        batch_size = 2
        backbone = CIT(img_size=224, embed_dim=96)
        model = CITGenePredictor(backbone, num_genes)
        model.to(device)
        
        x = torch.randn(batch_size, 3, 224, 224, device=device)
        output = model(x)
        
        # Check output shape and values
        assert output.shape == (batch_size, num_genes)
        assert torch.isfinite(output).all()
    
    def test_bottleneck_fusion(self, device, dummy123_gene_ids):
        """Test the fusion of CNN and transformer features."""
        num_genes = len(dummy123_gene_ids)
        backbone = CIT(img_size=224, embed_dim=96)
        model = CITGenePredictor(backbone, num_genes)
        model.to(device)
        
        x = torch.randn(1, 3, 224, 224, device=device)
        
        # Hook to capture intermediate tensors
        bottleneck_features = []
        def hook_fn(module, input, output):
            bottleneck_features.append(output)
        
        # Register forward hook on head
        handle = model.head.register_forward_hook(hook_fn)
        
        # Forward pass
        model(x)
        
        # Check bottleneck dimension (should be CNN4 + Swin4 features)
        expected_channels = model.cit.embed_dim * 8 * 2  # As per implementation
        assert bottleneck_features[0].shape[1] == expected_channels
        
        handle.remove()
    
    def test_gradient_flow(self, device, dummy123_gene_ids):
        """Test gradient computation through the model."""
        num_genes = len(dummy123_gene_ids[:30])  # Use subset for faster testing
        backbone = CIT(img_size=224, embed_dim=96)
        model = CITGenePredictor(backbone, num_genes)
        model.to(device)
        
        x = torch.randn(1, 3, 224, 224, device=device, requires_grad=True)
        output = model(x)
        loss = output.sum()
        loss.backward()
        
        # Check input gradients
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        
        # Check model gradients
        backbone_has_grads = any(
            param.grad is not None and param.requires_grad
            for param in model.cit.parameters()
        )
        head_has_grads = any(
            param.grad is not None and param.requires_grad
            for param in model.head.parameters()
        )
        
        assert backbone_has_grads, "Backbone should have gradients"
        assert head_has_grads, "Gene head should have gradients"
    
    def test_eval_mode_consistency(self, device, dummy123_gene_ids):
        """Test model consistency in evaluation mode."""
        num_genes = len(dummy123_gene_ids[:25])
        backbone = CIT(img_size=224, embed_dim=96)
        model = CITGenePredictor(backbone, num_genes)
        model.to(device)
        model.eval()
        
        x = torch.randn(1, 3, 224, 224, device=device)
        
        # Multiple forward passes should give same results in eval mode
        with torch.no_grad():
            output1 = model(x)
            output2 = model(x)
        
        assert torch.allclose(output1, output2, rtol=1e-5)
        
        # Different inputs should give different outputs
        x2 = torch.randn(1, 3, 224, 224, device=device)
        with torch.no_grad():
            output3 = model(x2)
        
        assert not torch.allclose(output1, output3, rtol=1e-3)
    
    def test_parameter_count(self, device, dummy123_gene_ids):
        """Test that model has reasonable number of parameters."""
        num_genes = len(dummy123_gene_ids)
        backbone = CIT(img_size=224, embed_dim=96)
        model = CITGenePredictor(backbone, num_genes)
        
        total_params = sum(p.numel() for p in model.parameters())
        backbone_params = sum(p.numel() for p in model.cit.parameters())
        head_params = sum(p.numel() for p in model.head.parameters())
        
        # Basic sanity checks
        assert total_params > 10000  # At least 10K parameters
        assert total_params < 200_000_000  # Less than 200M parameters
        assert backbone_params + head_params == total_params  # All parameters accounted for
        assert head_params > 0  # Head should have parameters
