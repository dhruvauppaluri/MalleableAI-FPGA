from malleable.model import reference as dense_reference


def dense_layer(model, inputs, active_lanes=4):
    return dense_reference(model, inputs, active_lanes)


def legality(config):
    from compiler.fabric import legal_config
    return legal_config(config)
