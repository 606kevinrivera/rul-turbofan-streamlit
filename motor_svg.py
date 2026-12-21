"""Esquema simplificado (dibujo propio) del turbofán que simula C-MAPSS, con algunos de los sensores que usa el modelo."""

MARINO, AZUL, MEDIO, CLARO, TINTE, TINTA, PIZARRA, GRIS = (
    '#042C92', '#0268B2', '#5B8FD0', '#9DBEE3', '#DCE8F6', '#0B1220', '#5B6478', '#8A93A6')


def _sensor(x, y, lx, ly, texto, fuerte, ancla='middle'):
    """Punto del sensor, línea guía y etiqueta."""
    relleno, borde, peso = (MARINO, '#fff', 700) if fuerte else ('#fff', MEDIO, 500)
    return (f'<line x1="{x}" y1="{y}" x2="{lx}" y2="{ly + (-14 if ly > y else 6)}" stroke="{GRIS}" stroke-width="1.2" stroke-dasharray="3 3"/>'
            f'<circle cx="{x}" cy="{y}" r="8" fill="{relleno}" stroke="{borde}" stroke-width="2.5"/>'
            f'<text x="{lx}" y="{ly}" text-anchor="{ancla}" font-size="14" font-weight="{peso}" fill="{TINTA}">{texto}</text>')


def _modulo(x, y, texto, ancla='middle'):
    return f'<text x="{x}" y="{y}" text-anchor="{ancla}" font-size="13" fill="{PIZARRA}">{texto}</text>'


def esquema_motor() -> str:
    partes = [
        f'<svg viewBox="0 0 900 410" xmlns="http://www.w3.org/2000/svg" role="img" '
        f'aria-label="Esquema de un motor turbofán con sus módulos y algunos sensores" '
        f'style="width:100%;height:auto;font-family:\'Source Sans Pro\',\'Source Sans 3\',sans-serif">',
        '<defs><marker id="flecha" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0 0 L10 5 L0 10 z" fill="{CLARO}"/></marker></defs>',
        # flujo de aire
        f'<line x1="18" y1="205" x2="66" y2="205" stroke="{CLARO}" stroke-width="3" marker-end="url(#flecha)"/>',
        f'<line x1="150" y1="131" x2="690" y2="140" stroke="{CLARO}" stroke-width="2.5" marker-end="url(#flecha)"/>',
        f'<line x1="150" y1="279" x2="690" y2="270" stroke="{CLARO}" stroke-width="2.5" marker-end="url(#flecha)"/>',
        f'<line x1="712" y1="205" x2="790" y2="205" stroke="{CLARO}" stroke-width="3" marker-end="url(#flecha)"/>',
        _modulo(18, 230, 'Aire', 'start'), _modulo(800, 210, 'Escape', 'start'),
        # góndola (carcasa exterior)
        f'<polygon points="74,118 102,92 592,97 708,126 702,136 592,116 104,114" fill="{TINTE}" stroke="{CLARO}"/>',
        f'<polygon points="74,292 102,318 592,313 708,284 702,274 592,294 104,296" fill="{TINTE}" stroke="{CLARO}"/>',
        # carcasa del núcleo
        f'<rect x="150" y="148" width="492" height="7" rx="3.5" fill="#C9D6E8"/>',
        f'<rect x="150" y="255" width="492" height="7" rx="3.5" fill="#C9D6E8"/>',
        # ventilador y cono de entrada
        f'<rect x="118" y="116" width="16" height="178" rx="5" fill="{AZUL}"/>',
        f'<path d="M78 205 Q86 174 121 172 L121 238 Q86 236 78 205 Z" fill="{MARINO}"/>',
        # compresores, cámara de combustión y turbinas
        f'<polygon points="156,160 214,164 214,246 156,250" fill="{CLARO}"/>',
        f'<polygon points="224,164 360,178 360,232 224,246" fill="{MEDIO}"/>',
        *[f'<line x1="{x}" y1="{164 + (x - 224) * 14 / 136 + 3}" x2="{x}" y2="{246 - (x - 224) * 14 / 136 - 3}" stroke="#fff" stroke-opacity=".55" stroke-width="1.5"/>'
          for x in range(244, 360, 20)],
        f'<rect x="368" y="180" width="80" height="50" rx="12" fill="{MARINO}"/>',
        f'<polygon points="456,180 506,173 506,237 456,230" fill="{MEDIO}"/>',
        f'<polygon points="516,171 622,158 622,252 516,239" fill="{CLARO}"/>',
        f'<polygon points="630,186 704,205 630,224" fill="{GRIS}"/>',
        # nombres de los módulos (abajo, en dos filas)
        _modulo(126, 345, 'Ventilador'), _modulo(185, 372, 'Compresor de baja'), _modulo(292, 345, 'Compresor de alta'),
        _modulo(408, 372, 'Combustión'), _modulo(481, 345, 'Turbina de alta'), _modulo(569, 372, 'Turbina de baja'),
        _modulo(667, 345, 'Tobera'),
        # sensores (arriba, en dos filas)
        _sensor(126, 112, 126, 40, 'Nf · NRf', False),
        _sensor(216, 160, 216, 72, 'T24', False),
        _sensor(362, 178, 362, 40, 'Ps30 · P30', True),
        _sensor(481, 205, 500, 72, 'Nc · NRc', True),
        _sensor(624, 158, 640, 40, 'T50', False),
        # leyenda
        f'<circle cx="720" cy="372" r="7" fill="{MARINO}" stroke="#fff" stroke-width="2"/>',
        f'<text x="734" y="377" font-size="13" fill="{TINTA}">Los que más pesan</text>',
        f'<circle cx="720" cy="396" r="7" fill="#fff" stroke="{MEDIO}" stroke-width="2.5"/>',
        f'<text x="734" y="401" font-size="13" fill="{TINTA}">Otros sensores</text>',
        '</svg>',
    ]
    return ''.join(partes)

if __name__ == '__main__':
    import sys
    open(sys.argv[1], 'w').write('<!doctype html><meta charset="utf-8"><body style="margin:0;padding:24px;background:#fff;width:900px">'
                                 + esquema_motor() + '</body>')
