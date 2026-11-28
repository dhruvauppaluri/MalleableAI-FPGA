from .fabric import kind7_word, legal_config


def emit(schedule, config):
    if not legal_config(config):
        raise ValueError('refusing to emit an illegal configuration')
    words = []
    try:
        words.append(('kind7', kind7_word(config)))
    except ValueError:
        words.append(('profile-only', {
            'columns': config.active_columns, 'lanes': config.active_lanes,
            'tile_log2': config.tile_log2, 'mode': config.exec_mode,
        }))
    return {'config': words, 'program': [{'op': i.op, 'target': i.target, **i.meta} for i in schedule]}
