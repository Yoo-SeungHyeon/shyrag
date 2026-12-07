class RagError(Exception):
    pass


class ValidationError(RagError, ValueError):
    pass


class RenderError(RagError):
    pass


class ParseError(RagError):
    pass


class ChunkError(RagError, ValueError):
    pass


class EmbedError(RagError):
    pass


class RerankError(RagError):
    pass


class ToolsError(RagError):
    pass


class ComposeError(RagError):
    pass
