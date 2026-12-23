########################################################################
#
# @author : Chenyuan Zhang
# @when : Winter Semester 2025/2026
# @where : Harbin Institute of Technology
# @title : Expression Processor
# @component: utils
# @file : model_processor.py
#
########################################################################

from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import svd

from .settings import require, resolve_svd_stages, settings

if TYPE_CHECKING:
    from transformers import AutoModelForCausalLM


class HookModule:
    def __init__(self, model: "AutoModelForCausalLM" = None):
        self.model = model
        self.hook_list = []

    def add_layer_hooks(self, target_layers, modification_func):
        """
        Dynamically attach hooks to specific layers of the model.

        Args:
            model: Transformer model instance.
            target_layers (List[int]): Layer indices to hook.
            modification_func (Callable): Function to modify hidden states.

        Returns:
            List: Hook handles to be removed after inference.
        """

        hooks, layers = [], self.model.model.layers

        def create_hook(layer_idx):
            def hook_fn(module, _, output):
                # Modify hidden states during forward pass
                if torch.is_tensor(output):
                    return modification_func(output, layer_idx)
                elif isinstance(output, tuple) and len(output) > 0:
                    modified = modification_func(output[0], layer_idx)
                    return (modified,) + output[1:]
                return output
            return hook_fn

        for layer_idx in target_layers:
            if -len(layers) < layer_idx < len(layers):
                hooks.append(layers[layer_idx].register_forward_hook(create_hook(layer_idx)))
            else:
                print(f"Warning: Layer {layer_idx} is out of valid range.")

        self.hook_list.extend(hooks)

    def middle_layer_logic_extract(self, hidden_states, layer_idx, ms_components, lamda=settings["routing_lamda"]):
        """
        Modify hidden states by removing the linguistic bias subspace.

        Args:
            hidden_states (torch.Tensor): Hidden representations.
            layer_idx (int): Current layer index.
            ms_components (torch.Tensor): Middle-space components.
            lamda (float): Scaling coefficient.

        Returns:
            torch.Tensor: Modified hidden states.
        """
        M = ms_components[layer_idx]
        ling_diff = lamda * (hidden_states.float() @ M.float() @ M.float().T).to(hidden_states.dtype)
        return hidden_states - ling_diff

    def inverse_middle_layer_logic(self, hidden_states, layer_idx, ms_components, gamma_components, lang_id, lamda=settings["routing_lamda"]):
        """
        Reconstruct hidden states with language-specific features.

        Args:
            hidden_states (torch.Tensor): Hidden states after modification.
            layer_idx (int): Current layer index.
            ms_components (torch.Tensor): Middle-space components.
            gamma_components (torch.Tensor): Gamma components per language.
            lang_id (int): Index of language.
            lamda (float): Scaling coefficient.

        Returns:
            torch.Tensor: Restored hidden states.
        """
        M = ms_components[layer_idx - 1]
        G = gamma_components[layer_idx - 1]
        ling_diff = lamda * (M @ G[lang_id]).to(hidden_states.dtype)
        return hidden_states + ling_diff


    def remove_hooks(self):
        """
        Remove all registered hooks from the model.
        """
        for hook in self.hook_list:
            hook.remove()
        self.hook_list = []


def _truncated_svd(matrix: np.ndarray, rank: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the leading left vectors, singular values and right vectors."""
    U, s, Vt = svd(matrix, full_matrices=False)
    return U[:, :rank], s[:rank], Vt[:rank].T


def _refine_shared_offset(matrix: np.ndarray, ones: np.ndarray) -> np.ndarray:
    """Compute v / ||v||² with v = pinv(matrix.T) @ ones."""
    tol = require("svd_tolerance")
    U, s, Vt = svd(matrix.T, full_matrices=False)
    inverse = np.zeros_like(s)
    keep = s > tol
    inverse[keep] = 1.0 / s[keep]
    v = (Vt.T @ np.diag(inverse) @ U.T) @ ones
    norm_squared = np.linalg.norm(v) ** 2
    if norm_squared == 0:
        raise ValueError("Cannot refine the shared offset with a zero pseudoinverse solution.")
    return v / norm_squared


def expression_split(
    final_token_expression: torch.Tensor,
    r: int = settings["rank"],
    svd_stages: Optional[int] = None,
) -> Tuple:
    """Extract a language basis with optional fine-grained subspace refinement.

    Returns the shared offset (d, 1), basis (d, r) and coefficients (languages, r).
    """
    # Eqs. (4)-(5) illustrate the basic idea of estimating the language subspace via SVD.
    # The reported experiments used svd_stages=2, which estimates a shared
    # component, refines it via a pseudoinverse, then applies SVD to the residual.
    refine = resolve_svd_stages(svd_stages) == 2
    M = final_token_expression.detach().cpu().to(torch.float32).numpy()
    d, n_languages = M.shape
    if type(r) is not int or not 1 <= r <= min(d, n_languages):
        raise ValueError(f"rank must be between 1 and {min(d, n_languages)}")

    offset = np.zeros((d, 1), dtype=M.dtype)
    if refine:
        ones = np.ones((n_languages, 1))
        offset = (1 / d) * M @ ones

    basis, singular_values, coefficients = _truncated_svd(M - offset, r)
    if refine:
        # Reconstruct with unit singular weights before re-estimating the offset.
        reconstruction = offset + basis @ coefficients.T
        offset = _refine_shared_offset(reconstruction, ones)
        basis, _, coefficients = _truncated_svd(reconstruction - offset, r)
    else:
        coefficients = coefficients * singular_values

    return offset.tolist(), basis.tolist(), coefficients.tolist()


def get_similar_languages(hidden_state: torch.Tensor, sampling_size: int) -> List:
    '''
        Get the most similar languages based on the ms components.
    '''
    hidden_state = hidden_state.cpu().to(torch.float32).numpy()

    # Compute the norm of each row in the hidden state matrix
    hidden_state_norm = np.linalg.norm(hidden_state.T, axis=1, keepdims=True)

    # Normalize the hidden state matrix
    normalized_hidden_state = hidden_state.T / hidden_state_norm


    def _calculate_cosine_similarity(query: np.array, candidates: np.array) -> np.array:
        '''
            Calculate the cosine similarity between the query and candidates.
            args:
                query: The query vector.
                candidates: The candidate vectors.
            returns:
                similarities: The cosine similarity scores.
        '''
        similarities = candidates @ query.T

        query_norm = np.linalg.norm(query)
        candidates_norm = np.linalg.norm(candidates, axis=1)

        # Compute the cosine similarity
        similarities = similarities / (query_norm * candidates_norm)

        return similarities


    result = []
    for i in range(len(normalized_hidden_state)):
        query = normalized_hidden_state[i][:]
        similarities = _calculate_cosine_similarity(query, normalized_hidden_state)

        # Sort the similarities in descending order
        sorted_indices = np.argsort(similarities)[::-1]

        # Get the top k similar indices, excluding self

        filtered_indices = [idx for idx in sorted_indices if idx != i]
        top_k_indices = filtered_indices[:sampling_size]

        result.append(top_k_indices)

    return result


def get_coe_feature(all_hidden: torch.Tensor)->torch.Tensor:
    '''
        Compute the Coefficient of Efficiency (COE) feature for the given hidden states.
        args:
            all_hidden: The hidden states tensor of shape (batch_size, seq_length, hidden_size).
        returns:
            coe_features: The COE values for each sample in the batch.
    '''


    # all_hidden shape: (layer_id, [bath_size, seq_length, hidden_size])
    Z_l = torch.stack([layer.mean(dim=1) for layer in all_hidden], dim = 0)  # shape: (layer_id, batch_size, hidden_size)
    def M(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.norm(a - b, p = 2, dim = -1)

    def A(a, b, eps=settings["angle_epsilon"]):
        a_norm = F.normalize(a, dim=-1)
        b_norm = F.normalize(b, dim=-1)
        cos = (a_norm * b_norm).sum(dim=-1).clamp(-1 + eps, 1 - eps)
        return torch.acos(cos)

    L, B, _ = Z_l.shape
    F_h = torch.zeros(B, device = Z_l.device)

    M_ref = M(Z_l[0], Z_l[-1])
    A_ref = A(Z_l[0], Z_l[-1])
    M_ref = torch.clamp(M_ref, min=settings["reference_floor"])
    A_ref = torch.clamp(A_ref, min=settings["reference_floor"])
    for layer_id in range(L - 1):
        M_current = M(Z_l[layer_id], Z_l[layer_id + 1])
        A_current = A(Z_l[layer_id], Z_l[layer_id + 1])
        F_h_l = (M_current / (M_ref + settings["ratio_epsilon"])) - (A_current / (A_ref + settings["ratio_epsilon"]))
        F_h += F_h_l

    return (F_h / (L - 1)).unsqueeze(-1)  # shape: (B, 1)
