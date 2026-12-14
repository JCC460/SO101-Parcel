import json
import tempfile
import unittest
from pathlib import Path
from act import inspect_data

class MetadataTest(unittest.TestCase):
    def test_skills(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"meta").mkdir()
            for skill,n in [("push",6),("flip",12),("out",6)]:
                f={k:{"shape":[n]} for k in ["action","observation.state"]}
                f["observation.images.front"]={"shape":[480,640,3]}
                (root/"meta/info.json").write_text(json.dumps(dict(features=f,fps=30,total_episodes=1)))
                inspect_data(root,skill)
                with self.assertRaises(ValueError):
                    inspect_data(root,"flip" if n==6 else "push")
