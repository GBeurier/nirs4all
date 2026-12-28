import * as nirs4all from 'nirs4all';

const files = [new File([], 'Xcal.csv'), { name: 'Ycal.csv', bytes: new Uint8Array() }];
await nirs4all.dataset(files[0]);
await nirs4all.dataset(files);
await nirs4all.dataset({ train_x: 'Xcal.csv', train_y: 'Ycal.csv' }, null, { files });
