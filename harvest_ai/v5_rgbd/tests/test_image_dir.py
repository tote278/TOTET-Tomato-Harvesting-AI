import csv
import json

import numpy as np
from PIL import Image
import pytest

from harvest_ai.v5_rgbd.image_dir import ImageDirectory, export_results


class Detector:
    info = {'device': 'fixture'}

    def predict_rgb(self, rgb, image_id):
        assert rgb.shape == (96, 144, 3)
        return [dict(prediction_id=f'{image_id}-{i}', class_name=label, bbox_xyxy=box, confidence=.8)
                for i, label, box in [(1, 'l_fully_ripened', [34, 43, 65, 72]),
                                      (2, 'l_half_ripened', [99, 45, 132, 75]),
                                      (3, 'l_green', [4, 50, 22, 70])]]


@pytest.fixture
def directory(tmp_path):
    inputs = tmp_path/'input'
    inputs.mkdir()
    pixels = np.zeros((96, 144, 3), np.uint8)
    pixels[43:72, 34:65] = (220, 40, 20)
    pixels[24:45, 48:53] = (25, 170, 35)
    image = Image.fromarray(pixels)
    image.save(inputs/'B.PNG')
    image.save(inputs/'a.jpg')
    image.save(inputs/'c.JPEG')
    (inputs/'not-an-image.txt').write_text('ignore', encoding='utf-8')
    structures = lambda _image, _rois: ([dict(class_name='main_stem', bbox_xyxy_px=[8, 12, 18, 30])], [])
    return ImageDirectory(inputs, Detector(), structures), pixels


def test_catalog_native_rgb_and_single_fruit_2d_review(directory):
    source, pixels = directory
    entries = source.catalog()
    assert [row['name'] for row in entries] == ['a.jpg', 'B.PNG', 'c.JPEG']
    key = entries[1]['image_id']
    rgb, result = source.image(key)
    assert np.array_equal(rgb, pixels)
    assert result['width'] == 144 and result['height'] == 96
    assert result['labels'] == ['RESEARCH_ONLY', 'RGB_ONLY', 'NO_DEPTH_VALIDATION']
    assert {p['class_name'] for p in result['predictions']} == {'l_fully_ripened', 'l_half_ripened', 'l_green'}
    ripe = result['predictions'][0]['prediction_id']
    review = source.review(key, ripe)
    assert review['selected_fruit']['prediction_id'] == ripe
    assert review['status'] == 'NEEDS_REOBSERVATION'
    assert 'NO_DEPTH_VALIDATION' in review['reason_codes']
    assert review['cut_xyz_m'] is None
    assert review['branches'] and all(branch['prediction_id'] == ripe for branch in review['branches'])
    assert all(branch['cut_xyz_m'] is None and branch['association_status'] == 'UNVERIFIED'
               for branch in review['branches'])
    assert result['structure_boxes'][0]['class_name'] == 'main_stem'


def test_large_still_selection_uses_native_pixels_and_live_budget_stays_fixed(tmp_path):
    from harvest_ai.v5_rgbd.harvest import propose_rgb_branches

    image = np.zeros((800, 800, 3), np.uint8)
    image[240:560, 240:560] = (220, 50, 20)
    image[100:250, 398:403] = (25, 170, 35)
    Image.fromarray(image).save(tmp_path/'large.png')
    fruit = dict(prediction_id='image-00001-1', class_name='l_fully_ripened', bbox_xyxy=[240,240,560,560], confidence=.8)
    detector = Detector()
    detector.predict_rgb = lambda rgb, key: [fruit]
    source = ImageDirectory(tmp_path, detector, lambda rgb, rois: ([], []))
    assert propose_rgb_branches(image, fruit, [], [], [])['reason_codes'] == ['RESEARCH_ROI_BUDGET']
    branches = source.review('image-00001', fruit['prediction_id'])['branches']
    assert len(branches)==1 and branches[0]['centerline_uv'][0][0] == 400


def test_review_scope_and_export(directory, tmp_path):
    source, _ = directory
    first, second, _ = [entry['image_id'] for entry in source.catalog()]
    _, data = source.image(first)
    with pytest.raises(ValueError, match='chín|ripe'):
        source.review(first, data['predictions'][1]['prediction_id'])
    with pytest.raises(ValueError, match='chín|ripe'):
        source.review(second, data['predictions'][0]['prediction_id'])
    with pytest.raises(KeyError):
        source.image('../secret')
    out = export_results(source, tmp_path/'export', selected={first: data['predictions'][0]['prediction_id']})
    rows = list(csv.DictReader((out/'summary.csv').open(encoding='utf-8-sig', newline='')))
    assert len(rows) == 3 and rows[0]['status'] == 'NEEDS_REOBSERVATION'
    assert rows[1]['status'] == 'UNSELECTED'
    review = json.loads((out/first/'harvest_review.json').read_bytes())
    assert review['selected_fruit']['prediction_id'] == data['predictions'][0]['prediction_id']
    assert json.loads((out/first/'predictions.json').read_bytes())['source_sha256'] == data['source_sha256']
    assert Image.open(out/first/'overlay.png').size == (144, 96)
    with pytest.raises(FileExistsError):
        export_results(source, out)


def test_exif_orientation_and_invalid_image_isolated(directory, tmp_path):
    source, _ = directory
    path = source.root/'rotated.jpeg'
    exif = Image.Exif()
    exif[274] = 6
    Image.new('RGB', (96, 144), 'green').save(path, exif=exif)
    (source.root/'corrupt.png').write_bytes(b'bad image')
    source = ImageDirectory(source.root, source.detector)
    key = next(row['image_id'] for row in source.catalog() if row['name']=='rotated.jpeg')
    assert source.image(key)[0].shape == (96, 144, 3)
    out = export_results(source, tmp_path/'result')
    rows = list(csv.DictReader((out/'summary.csv').open(encoding='utf-8-sig', newline='')))
    assert len(rows) == 5 and next(row for row in rows if row['name']=='corrupt.png')['status']=='IMAGE_ERROR'


def test_image_dashboard_loopback_download_and_no_live_routes(directory):
    from http.client import HTTPConnection
    from io import BytesIO
    from threading import Thread
    from zipfile import ZipFile

    from harvest_ai.v5_rgbd.image_dashboard import make_server

    source, pixels = directory
    with make_server(0, source) as server:
        background = Thread(target=server.serve_forever)
        background.start()
        try:
            def get(path, headers=None):
                connection = HTTPConnection('127.0.0.1', server.server_port, timeout=3)
                try:
                    connection.request('GET', path, headers=headers or {})
                    response = connection.getresponse()
                    return response.status, response.read()
                finally:
                    connection.close()

            status, payload = get('/api/images')
            assert status == 200 and json.loads(payload)['source'] == 'image_dir'
            assert get('/', {'Host':'outside.invalid'})[0] == 403
            assert get('/api/status')[0] == 404
            base = '/api/images/image-00002'
            status, image = get(base+'/rgb.png')
            assert status == 200 and np.array_equal(np.asarray(Image.open(BytesIO(image))), pixels)
            status, original = get(base+'/original')
            assert status == 200 and original == (source.root/'B.PNG').read_bytes()
            assert get(base+'/review?selected=image-00002-2')[0] == 400
            assert get(base+'/review?selected=image-00001-1')[0] == 400
            status, zipped = get(base+'/export.zip?selected=image-00002-1')
            assert status == 200
            with ZipFile(BytesIO(zipped)) as archive:
                assert set(archive.namelist())=={'overlay.png','predictions.json','harvest_review.json','summary.csv'}
                assert json.loads(archive.read('harvest_review.json'))['selected_fruit']['prediction_id']=='image-00002-1'
        finally:
            server.shutdown()
            background.join(3)


def test_extract_video_nominal_intervals_and_refuses_overwrite(tmp_path, monkeypatch):
    from harvest_ai.v5_rgbd import extract_frames_from_video as extract

    source = tmp_path/'scene.mp4'
    source.write_bytes(b'stub')
    created = []

    class Capture:
        def __init__(self, _path):
            self.index = 0
            self.released = False
            created.append(self)

        def get(self, prop):
            return 10.0

        def isOpened(self):
            return True

        def read(self):
            self.index += 1
            return self.index <= 6, np.full((8, 12, 3), self.index, dtype=np.uint8)

        def release(self):
            self.released = True

    monkeypatch.setattr(extract.cv2, 'VideoCapture', Capture)
    out = extract.extract_frames(source, tmp_path/'every_two', every_n_frames=2)
    assert len(list(out.glob('*.png'))) == 3
    out = extract.extract_frames(source, tmp_path/'every_025', every_seconds=.25)
    manifest = json.loads((out/'frames.json').read_bytes())
    assert [row['source_frame_index'] for row in manifest['frames']] == [0, 3, 5]
    assert all(job.released for job in created)
    with pytest.raises(FileExistsError):
        extract.extract_frames(source, out, every_n_frames=2)
