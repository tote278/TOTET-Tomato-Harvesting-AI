"""Fetch only the missing official YOLO11n Pose initialization asset; no dataset or training."""
from wur_dataset import HARVEST,write_json
from acquire_public_data import download_verified

def main():
    folder=HARVEST/'models/pretrained'
    url='https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-pose.pt'
    digest='869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0'
    result=download_verified(url,folder/'yolo11n-pose.pt',6255593,digest)
    manifest={'source':'Ultralytics official GitHub release v8.4.0','asset_id':340060946,'url':url,
        'publisher_digest_source':'https://api.github.com/repos/ultralytics/assets/releases/tags/v8.4.0',
        'purpose':'COCO pose initialization only; 17 pretrained keypoints, not a trained WUR six-point model',
        'license_review':'Ultralytics upstream AGPL-3.0 / Enterprise; project deployment review remains required',**result}
    write_json(folder/'yolo11n-pose.source.json',manifest)
    print('PASS: official initialization file size and GitHub publisher SHA-256 verified; no model training.')
if __name__=='__main__':main()
