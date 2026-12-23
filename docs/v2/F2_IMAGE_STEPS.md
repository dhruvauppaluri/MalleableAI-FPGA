# From checkpoint to a running card

The owner approved creating the image on 2026-12-22. Other new paid resources still need a
yes. AWS's own guide is `docs-rtd/source/hdk/README.rst` in the aws-fpga repository.

## Owner, once: let the instance create images

In the AWS console:

1. **S3 → Create bucket**, in the instance's region, all defaults (public access blocked).
2. **IAM → Roles → Create role**, AWS service, EC2. Name it `malleable-f2-image`.
3. Open the role, **Add permissions → Create inline policy → JSON**, paste the policy below
   with the bucket's name in both places.
4. **EC2 → Instances →** the F2 instance **→ Actions → Security → Modify IAM role**, choose
   `malleable-f2-image`.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow",
     "Action": ["ec2:CreateFpgaImage", "ec2:DescribeFpgaImages"],
     "Resource": "*"},
    {"Effect": "Allow",
     "Action": ["s3:GetBucketLocation", "s3:ListBucket"],
     "Resource": "arn:aws:s3:::BUCKET-NAME"},
    {"Effect": "Allow",
     "Action": ["s3:GetObject", "s3:PutObject"],
     "Resource": "arn:aws:s3:::BUCKET-NAME/*"}
  ]
}
```

The role gives short-lived credentials to the instance, so no key is copied anywhere. It
cannot start instances, delete anything or read other buckets.

## Cost

The instance bills by the hour while it is on. The bucket holds one build of a few hundred
megabytes. An older AWS FAQ says images themselves have no extra charge; the current F2
pages do not state it either way, so check the bill after the first one.

## Build, create, load, measure

1. `f2/cl/setup_cl.sh DEST/cl_malleable`, then in `build/scripts`:
   `./aws_build_dcp_from_cl.py -c cl_malleable`. Use a result only if the post-route timing
   report has no violation.
2. Copy the `Developer_CL.tar` to the bucket, call `aws ec2 create-fpga-image`, and wait for
   `available` in `describe-fpga-images`.
3. `sudo fpga-load-local-image -S 0 -I agfi-...`
4. `sudo .venv/bin/python -m tools.f2.run_card --card PCI_ADDRESS OUTPUT.json`, first with
   `--shape qwen`, then `--checkpoint` or a `--prepare`d run. It fails on the first word that
   differs from the integer reference. The image has a head size of 128, so the tiny and
   stories shapes run only in simulation. Done on 2026-12-23:
   [results](evidence/f2-card-20261223/README.md).
