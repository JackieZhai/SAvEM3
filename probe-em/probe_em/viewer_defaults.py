"""Initial display and chunk cache settings for Neuroglancer viewers."""


def apply_viewer_defaults(state):
    """Set defaults once, leaving the viewer's controls free to change them."""
    state.layout = {'type': '4panel-alt', 'orthographicProjection': True}
    state.show_axis_lines = True
    state.show_slices = False
    # Neuroglancer displays byte limits in decimal units (1 G = 10**9 bytes).
    state.gpu_memory_limit = 4_000_000_000
    state.system_memory_limit = 8_000_000_000
