"""Removal of large coloured fills from PDF drawings before rendering.

Strokes, text and black ink are kept. The original PDF file is not changed.
"""
from contextlib import contextmanager
from io import BytesIO
import cv2
import fitz
import numpy as np

MIN_FILL_AREA_MM2 = 25.0
MIN_FILL_WIDTH_MM = 2.0
MIN_COLOUR_SPREAD = 0.08
MAX_FORM_DEPTH = 24
VERSION = 'pdf_coloured_fill_objects_and_images_v2'
IMAGE_SATURATION_MIN = 40
IMAGE_CHANNEL_SPREAD_MIN = 20
IMAGE_PRESERVE_DARK_MAX = 40
_PT_PER_MM = 72.0 / 25.4


def filter_signature():
    return dict(version=VERSION, min_fill_area_mm2=MIN_FILL_AREA_MM2,
                min_fill_width_mm=MIN_FILL_WIDTH_MM,
                min_colour_spread=MIN_COLOUR_SPREAD,
                image_saturation_min=IMAGE_SATURATION_MIN,
                image_channel_spread_min=IMAGE_CHANNEL_SPREAD_MIN,
                image_preserve_dark_max=IMAGE_PRESERVE_DARK_MAX)


def ink_grayscale(rgb):
    """Minimum channel retains blue/cyan/red/yellow strokes as dark ink."""
    return np.asarray(rgb, dtype=np.uint8).min(axis=2)


def _compose(a, b):
    aa, ab, ac, ad, ae, af = a
    ba, bb, bc, bd, be, bf = b
    return (aa*ba+ac*bb, ab*ba+ad*bb, aa*bc+ac*bd,
            ab*bc+ad*bd, aa*be+ac*bf+ae, ab*be+ad*bf+af)


def _point(matrix, x, y):
    a, b, c, d, e, f = matrix
    return (a*x+c*y+e, b*x+d*y+f)


def _rgb(space, operands):
    v = [float(x) for x in operands]
    if space == '/DeviceRGB' and len(v) == 3:
        return tuple(v)
    if space == '/DeviceGray' and len(v) == 1:
        return (v[0],)*3
    if space == '/DeviceCMYK' and len(v) == 4:
        c, m, y, k = v
        return (1-min(1, c+k), 1-min(1, m+k), 1-min(1, y+k))
    return None


def _large_fill(subpaths, colour):
    if colour is None or max(colour)-min(colour) < MIN_COLOUR_SPREAD:
        return None
    paths = [p for p in subpaths if len(p) >= 3]
    if not paths:
        return None
    points = np.asarray([xy for p in paths for xy in p], np.float32)
    if not np.isfinite(points).all():
        return None
    if len(np.unique(points, axis=0)) <= 3:
        return None
    signed_areas = []
    for path in paths:
        p = np.asarray(path, float)
        q = np.roll(p, -1, axis=0)
        signed_areas.append(float(np.sum(p[:, 0]*q[:, 1]-q[:, 0]*p[:, 1]))/2)
    area = abs(sum(signed_areas)) / _PT_PER_MM**2
    rectangle = cv2.minAreaRect(points)
    width = min(rectangle[1]) / _PT_PER_MM
    if area < MIN_FILL_AREA_MM2 or width < MIN_FILL_WIDTH_MM:
        return None
    return dict(area_mm2=round(area, 3), width_mm=round(width, 3),
                colour=list(colour), bbox_points=[*points.min(axis=0).tolist(),
                                                *points.max(axis=0).tolist()])


def _clean_image_regions(rgb, matrix):
    """Classify colour components by physical area AND presence of broad ink."""
    height, width = rgb.shape[:2]
    a, b, c, d, _, _ = matrix
    pixel_area = abs(a*d-b*c) / (width*height*_PT_PER_MM**2)
    pixel_x = np.hypot(a, b) / (width*_PT_PER_MM)
    pixel_y = np.hypot(c, d) / (height*_PT_PER_MM)
    if min(pixel_area, pixel_x, pixel_y) <= 1e-12:
        return rgb, []
    kx = max(3, int(np.ceil(MIN_FILL_WIDTH_MM/pixel_x)) | 1)
    ky = max(3, int(np.ceil(MIN_FILL_WIDTH_MM/pixel_y)) | 1)
    if kx > width or ky > height:
        return rgb, []
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    maximum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    colour = ((hsv[:, :, 1] >= IMAGE_SATURATION_MIN) &
              (maximum-minimum >= IMAGE_CHANNEL_SPREAD_MIN) &
              (maximum > IMAGE_PRESERVE_DARK_MAX)).astype(np.uint8)
    del hsv, maximum, minimum
    if not np.any(colour):
        return rgb, []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(colour, 8)
    broad = cv2.morphologyEx(colour, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx,ky)),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    broad_counts = np.bincount(labels[broad > 0], minlength=count)
    remove = np.zeros(count, dtype=bool)
    regions = []
    for label in range(1, count):
        area = float(stats[label, cv2.CC_STAT_AREA])*pixel_area
        broad_area = float(broad_counts[label])*pixel_area
        if area < MIN_FILL_AREA_MM2 or broad_area < MIN_FILL_AREA_MM2:
            continue
        remove[label] = True
        regions.append(dict(kind='embedded_image_colour_region',
                            area_mm2=round(area,3), broad_area_mm2=round(broad_area,3),
                            bbox_pixels=stats[label,:4].astype(int).tolist(),
                            removed_pixels=int(stats[label,cv2.CC_STAT_AREA])))
    if not regions:
        return rgb, []
    result = rgb.copy()
    result[remove[labels]] = 255
    return result, regions


class _Cleaner:
    def __init__(self, pdf, pikepdf):
        self.pdf = pdf
        self.pikepdf = pikepdf
        self.name_counter = 0
        self.report = dict(settings=filter_signature(), removed_fills=[],
                           preserved_images=0, preserved_shadings=0,
                           unhandled_colour_sets=0, preserved_deep_forms=0,
                           inspected_images=[], cleaned_images=[])
        self.page_number = 0

    def clean_image(self, obj, matrix, resource_name):
        pk = self.pikepdf
        record = dict(page=self.page_number, resource=str(resource_name),
                      object_id=list(obj.objgen),
                      width=int(obj.get('/Width',0)), height=int(obj.get('/Height',0)))
        self.report['inspected_images'].append(record)
        if bool(obj.get('/ImageMask',False)):
            record['status'] = 'preserved_stencil'
            return None, 0
        mask = obj.get('/Mask')
        if mask is not None and isinstance(mask, pk.Array):
            record['status'] = 'preserved_colour_key_mask'
            return None, 0
        decode = obj.get('/Decode')
        if decode is not None:
            values = list(map(float, decode))
            if values != [0.,1.]*(len(values)//2):
                record['status'] = 'preserved_custom_decode'
                return None, 0
        try:
            image = pk.PdfImage(obj)
            try:
                pil = image.as_pil_image(apply_mask=False)
            except TypeError:
                pil = image.as_pil_image()
            if pil.mode in ('RGBA','LA'):
                record['status'] = 'preserved_unexpected_alpha'
                return None, 0
            rgb = np.asarray(pil.convert('RGB'), dtype=np.uint8)
            result, regions = _clean_image_regions(rgb, matrix)
            if not regions:
                record['status'] = 'preserved_no_large_colour_regions'
                return None, 0
            clone = self.pdf.make_stream(np.ascontiguousarray(result).tobytes())
            clone['/Type'] = pk.Name('/XObject')
            clone['/Subtype'] = pk.Name('/Image')
            clone['/Width'] = result.shape[1]
            clone['/Height'] = result.shape[0]
            clone['/BitsPerComponent'] = 8
            clone['/ColorSpace'] = pk.Name('/DeviceRGB')
            for key in ('/SMask','/Mask','/Interpolate','/Intent'):
                if key in obj:
                    clone[key] = obj[key]
            for region in regions:
                region.update(page=self.page_number, resource=str(resource_name))
            self.report['removed_fills'].extend(regions)
            record.update(status='cleaned', removed_region_count=len(regions))
            self.report['cleaned_images'].append(dict(record))
            return clone, len(regions)
        except Exception as exc:
            record.update(status='preserved_decode_or_cleanup_error',
                          error=f'{type(exc).__name__}: {exc}')
            return None, 0

    def rewrite(self, stream, resources, state=None, depth=0):
        pk = self.pikepdf
        resources = pk.Dictionary(resources)
        if '/XObject' in resources:
            resources['/XObject'] = pk.Dictionary(resources['/XObject'])
        matrix, colour, space = state or ((1., 0., 0., 1., 0., 0.), (0.,)*3, '/DeviceGray')
        stack = []
        paths = []
        current = None
        text_depth = 0
        output = []
        changes = 0
        for instruction in pk.parse_content_stream(stream):
            if isinstance(instruction, pk.ContentStreamInlineImage):
                self.report['preserved_images'] += 1
                output.append(instruction)
                continue
            operands, operator = instruction
            op = str(operator)
            replacement = instruction
            if op == 'q':
                stack.append((matrix, colour, space))
            elif op == 'Q':
                if not stack:
                    raise ValueError('Unbalanced PDF graphics state; cleanup stopped.')
                matrix, colour, space = stack.pop()
            elif op == 'cm':
                matrix = _compose(matrix, tuple(float(v) for v in operands))
            elif op in ('rg', 'g', 'k'):
                space = {'rg':'/DeviceRGB', 'g':'/DeviceGray', 'k':'/DeviceCMYK'}[op]
                colour = _rgb(space, operands)
            elif op == 'cs':
                space = str(operands[0])
                if space not in ('/DeviceRGB', '/DeviceGray', '/DeviceCMYK'):
                    alias = resources.get('/ColorSpace', {}).get(space)
                    space = str(alias) if alias is not None else space
                colour = (0.,)*3 if space in ('/DeviceRGB','/DeviceGray') else None
            elif op in ('sc', 'scn'):
                try:
                    colour = _rgb(space, operands)
                except (ValueError, TypeError):
                    colour = None
                if colour is None:
                    self.report['unhandled_colour_sets'] += 1
            elif op == 'BT':
                text_depth += 1
            elif op == 'ET':
                text_depth = max(0, text_depth-1)
            elif op == 'm':
                current = [_point(matrix, *map(float, operands))]
                paths.append(current)
            elif op == 'l' and current is not None:
                current.append(_point(matrix, *map(float, operands)))
            elif op in ('c', 'v', 'y') and current:
                p0 = np.asarray(current[-1], float)
                numbers = list(map(float, operands))
                if op == 'c':
                    p1, p2, p3 = (_point(matrix, *numbers[k:k+2]) for k in (0,2,4))
                elif op == 'v':
                    p1, p2, p3 = p0, _point(matrix, *numbers[:2]), _point(matrix, *numbers[2:])
                else:
                    p1 = _point(matrix, *numbers[:2])
                    p2 = p3 = _point(matrix, *numbers[2:])
                p1, p2, p3 = map(lambda v: np.asarray(v, float), (p1,p2,p3))
                for t in np.linspace(0., 1., 17)[1:]:
                    p = (1-t)**3*p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t*t*p2 + t**3*p3
                    current.append(tuple(p))
            elif op == 're':
                x, y, w, h = map(float, operands)
                current = [_point(matrix, xx, yy) for xx, yy in
                           ((x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y))]
                paths.append(current)
            elif op == 'h' and current:
                current.append(current[0])
            elif op in ('f', 'F', 'f*', 'B', 'B*', 'b', 'b*', 'S', 's', 'n'):
                fill = op in ('f','F','f*','B','B*','b','b*')
                candidate = _large_fill(paths, colour) if fill and not text_depth else None
                if candidate:
                    new_op = 's' if op in ('b','b*') else 'S' if op in ('B','B*') else 'n'
                    replacement = pk.ContentStreamInstruction([], pk.Operator(new_op))
                    candidate.update(page=self.page_number, operator=op)
                    self.report['removed_fills'].append(candidate)
                    changes += 1
                paths = []
                current = None
            elif op == 'sh':
                self.report['preserved_shadings'] += 1
            elif op == 'Do':
                objects = resources.get('/XObject', {})
                obj = objects.get(operands[0])
                if obj is not None and str(obj.get('/Subtype', '')) == '/Form':
                    if depth >= MAX_FORM_DEPTH:
                        self.report['preserved_deep_forms'] += 1
                    else:
                        form_matrix = tuple(float(v) for v in obj.get('/Matrix', [1,0,0,1,0,0]))
                        data, new_resources, form_changes = self.rewrite(
                            obj, obj.get('/Resources', resources),
                            (_compose(matrix, form_matrix), colour, space), depth+1)
                        if form_changes:
                            clone = self.pdf.make_stream(data)
                            for key, value in obj.items():
                                if str(key) not in ('/Length','/Filter','/DecodeParms','/Resources'):
                                    clone[key] = value
                            clone['/Resources'] = new_resources
                            self.name_counter += 1
                            name = pk.Name(f'/TGOFillClean{self.name_counter}')
                            while name in objects:
                                self.name_counter += 1
                                name = pk.Name(f'/TGOFillClean{self.name_counter}')
                            resources['/XObject'][name] = clone
                            replacement = pk.ContentStreamInstruction([name], pk.Operator('Do'))
                            changes += form_changes
                elif obj is not None and str(obj.get('/Subtype','')) == '/Image':
                    clone, image_changes = self.clean_image(obj, matrix, operands[0])
                    if clone is not None:
                        self.name_counter += 1
                        name = pk.Name(f'/TGOImageClean{self.name_counter}')
                        while name in objects:
                            self.name_counter += 1
                            name = pk.Name(f'/TGOImageClean{self.name_counter}')
                        resources['/XObject'][name] = clone
                        replacement = pk.ContentStreamInstruction([name], pk.Operator('Do'))
                        changes += image_changes
                    else:
                        self.report['preserved_images'] += 1
            output.append(replacement)
        return pk.unparse_content_stream(output), resources, changes


@contextmanager
def cleaned_pdf(pdf_path):
    """Yield a temporary PyMuPDF document and cleanup diagnostics."""
    try:
        import pikepdf
    except ImportError as exc:
        raise ImportError('Install PDF fill cleanup: python -m pip install pikepdf') from exc
    buffer = BytesIO()
    with pikepdf.open(str(pdf_path)) as pdf:
        cleaner = _Cleaner(pdf, pikepdf)
        for index, page in enumerate(pdf.pages):
            cleaner.page_number = index+1
            unit = float(page.obj.get('/UserUnit', 1))
            data, resources, changes = cleaner.rewrite(page, page.resources,
                ((unit,0.,0.,unit,0.,0.), (0.,)*3, '/DeviceGray'))
            if changes:
                page.obj['/Contents'] = pdf.make_stream(data)
                page.obj['/Resources'] = resources
        cleaner.report['removed_fill_count'] = len(cleaner.report['removed_fills'])
        cleaner.report['cleaned_image_count'] = len(cleaner.report['cleaned_images'])
        pdf.save(buffer)
        report = cleaner.report
    doc = fitz.open(stream=buffer.getvalue(), filetype='pdf')
    try:
        yield doc, report
    finally:
        doc.close()
