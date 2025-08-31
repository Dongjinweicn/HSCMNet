from .mscmr import build


def build_dataset(image_set, args):
    if args.dataset == 'pA-CMR':
        print(f'{args.dataset}')
        return build(image_set, args)
    raise ValueError(f'dataset {args.dataset} not supported')
