from gsr.schema import FrameRecord, write_jsonl, read_jsonl


def test_frame_record_roundtrips_through_jsonl(tmp_path):
    records = [
        FrameRecord(frame_id="2033000001", track_id=1, role="referee", team=None, jersey=None,
                    x_img=1472.0, y_img=938.0, w_img=62.0, h_img=140.0, x_pitch=18.28, y_pitch=34.48),
        FrameRecord(frame_id="2033000001", track_id=4, role="ball", team=None, jersey=None,
                    x_img=1425.0, y_img=416.0, w_img=8.0, h_img=8.0, x_pitch=55.81, y_pitch=1.41),
    ]
    path = tmp_path / "seq.jsonl"

    write_jsonl(records, path)
    loaded = read_jsonl(path)

    assert loaded == records
