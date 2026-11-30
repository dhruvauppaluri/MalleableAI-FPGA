class OpenTpuRetired(RuntimeError):
    """OpenTPU is not in the tree. Use compiler/ and rtl/ (ADR-0011)."""


def refuse(what='OpenTPU'):
    raise OpenTpuRetired(
        what + ' was removed. Execution is the Malleable V2 fabric '
        '(compiler/, optimizer/, rtl/). See docs/adr/0011-retire-opentpu-use-v2-fabric.md'
    )
