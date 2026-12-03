"""Fit record and length exponents to the article's complete capacity table."""
import argparse
import json
from pathlib import Path
from scaling_law_fit import bootstrap_alpha_beta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=2000)
    args=p.parse_args()
    data=json.loads(args.summary.read_text())
    cells=data['master']['scaling']['alpha_beta']['cells']
    result=bootstrap_alpha_beta(cells,args.bootstrap,0)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main()
