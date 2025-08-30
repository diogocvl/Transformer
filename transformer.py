import torch
from torch import nn
import torch.nn.functional as F
import math

class FeedForward(nn.Module):
    """
    One-hidden-layer network:
      input -> Linear -> ReLU -> Linear -> output
    """
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        x has dimension (n, d_model).
        Apply the MLP to each of the n embeddings.
        '''
        return self.fc2(F.relu(self.fc1(x)))


class AttentionBlock(nn.Module):
    def __init__(self, d_model, dk, dv):
        '''Create three learnable matrices, two of dimension d_model x dk and another of dimension d_model x dv'''
        super().__init__()

        self.dk = dk

        self.wq = nn.Linear(d_model, dk, bias=False)
        self.wk = nn.Linear(d_model, dk, bias=False)
        self.wv = nn.Linear(d_model, dv, bias=False)


    def forward(self, x: torch.Tensor, mask=False) -> torch.Tensor:
        Q = self.wq(x)
        K = self.wk(x)
        V = self.wv(x)

        H = (Q @ K.T) / math.sqrt(self.dk)

        if mask:
            n = H.size(0)
            m = torch.triu(torch.ones(n, n, dtype=torch.bool, device=H.device), diagonal=1)
            H = H.masked_fill(m, float('-inf'))

        A = F.softmax(H, dim=-1)

        return A @ V
    
class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, d_model, h, dv, dk):
        super().__init__()

        self.h = h
        self.wo = nn.Linear(dv*h, d_model, bias=False)

        self.heads = nn.ModuleList([
            AttentionBlock(d_model=d_model, dk=dk, dv=dv) for _ in range(h)
        ])

    def forward(self, x, mask=False) -> torch.Tensor:
        heads_out = [head(x, mask) for head in self.heads]
        concat = torch.cat(heads_out, dim=-1)
        return self.wo(concat)


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, dk, dv):
        '''Create three learnable matrices, two of dimension d_model x dk and another of dimension d_model x dv'''
        super().__init__()

        self.dk = dk

        self.wq = nn.Linear(d_model, dk, bias=False)
        self.wk = nn.Linear(d_model, dk, bias=False)
        self.wv = nn.Linear(d_model, dv, bias=False)


    def forward(self, input: torch.Tensor, output: torch.Tensor, mask=False) -> torch.Tensor:
        '''
        Input has dimension n x d_model and so does output.
        '''
        Q = self.wq(output)
        K = self.wk(input)
        V = self.wv(input)

        H = (Q @ K.T) / math.sqrt(self.dk)
        A = F.softmax(H, dim=-1)

        return A @ V
    

class MultiHeadCrossAttentionBlock(nn.Module):
    def __init__(self, d_model, h, dv, dk):
        '''Create three learnable matrices, two of dimension d_model x dk and another of dimension d_model x dv'''
        super().__init__()

        self.h = h
        self.wo = nn.Linear(dv*h, d_model, bias=False)

        self.heads = nn.ModuleList([
            CrossAttentionBlock(d_model=d_model, dk=dk, dv=dv) for _ in range(h)
        ])

    def forward(self, input, output) -> torch.Tensor:
        '''
        Input has dimension n x d_model and so does output.
        '''
        heads_out = [head(input, output) for head in self.heads]
        return self.wo(torch.cat(heads_out, dim=-1))
    

class TransformerEncoder(nn.Module):
    def __init__(self, d_model, h, dv, dk, mlp_hidden_dim):
        '''
        '''
        super().__init__()

        self.attention = MultiHeadAttentionBlock(d_model=d_model, h=h, dv=dv, dk=dk)
        self.mlp = FeedForward(d_model=d_model, hidden_dim=mlp_hidden_dim)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)


    def forward(self, x) -> torch.Tensor:
        '''
        Input x has dimension n x d_model.
        '''

        attention_out = self.attention(x)
        z = self.ln1(x + attention_out)

        mlp_out = self.mlp(z)
        return self.ln2(z + mlp_out)
    

class TransformerDecoder(nn.Module):
    def __init__(self, d_model, h, dv, dk, mlp_hidden_dim):
        '''
        '''
        super().__init__()

        self.masked_attention = MultiHeadAttentionBlock(d_model=d_model, h=h, dv=dv, dk=dk)
        self.cross_attention = MultiHeadCrossAttentionBlock(d_model=d_model, h=h, dv=dv, dk=dk)
        self.mlp = FeedForward(d_model=d_model, hidden_dim=mlp_hidden_dim)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)

    def forward(self, input, output) -> torch.Tensor:
        '''
        Input has dimension n x d_model, and so does output.
        '''

        masked_attention_out = self.masked_attention(output, mask=True)
        z_out = self.ln1(output + masked_attention_out)

        cross_attention_out = self.cross_attention(input, z_out)
        z_out = self.ln2(z_out + cross_attention_out)

        mlp_out = self.mlp(z_out)
        return self.ln3(z_out + mlp_out)
    

def positional_encoding(n, d, device=torch.device('cpu'), dtype=torch.float32):
    i = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)
    j = torch.arange(d, device=device, dtype=dtype).unsqueeze(0)

    denom = torch.pow(10000, (2 * (j // 2)) / d)

    pe = torch.zeros(n, d, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(i / denom[:, 0::2])
    pe[:, 1::2] = torch.cos(i / denom[:, 1::2])

    return pe

class Transformer(nn.Module):
    def __init__(self, d_model, h, dv, dk, mlp_hidden_dim, encoder_nr, decoder_nr, vocab_size):
        super().__init__()

        self.encoders = nn.ModuleList([ # d_model, h, dv, dk, mlp_hidden_dim
            TransformerEncoder(d_model=d_model, h=h, dv=dv, dk=dk, mlp_hidden_dim=mlp_hidden_dim) for _ in range(encoder_nr)
        ])

        self.decoders = nn.ModuleList([ # d_model, h, dv, dk, mlp_hidden_dim
            TransformerDecoder(d_model=d_model, h=h, dv=dv, dk=dk, mlp_hidden_dim=mlp_hidden_dim) for _ in range(decoder_nr)
        ])

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.linear = nn.Linear(d_model, vocab_size, bias=False)


    def forward(self, input, output) -> torch.Tensor:

        y = self.embedding(input)
        z = self.embedding(output)

        PE_in  = positional_encoding(y.size(0), y.size(1), device=y.device, dtype=y.dtype)
        PE_out = positional_encoding(z.size(0), z.size(1), device=z.device, dtype=z.dtype)

        y = y+PE_in
        z = z+PE_out

        for enc in self.encoders:
            y = enc(y)

        for dec in self.decoders:
            z = dec(y, z)

        return self.linear(z[-1])