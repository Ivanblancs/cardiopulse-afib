import { zipSync } from 'fflate';

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function downloadSamplePairZip(sample) {
  const [datRes, heaRes] = await Promise.all([fetch(sample.dat_url), fetch(sample.hea_url)]);
  const [datBuf, heaBuf] = await Promise.all([datRes.arrayBuffer(), heaRes.arrayBuffer()]);
  const zipped = zipSync({
    [sample.dat_filename]: new Uint8Array(datBuf),
    [sample.hea_filename]: new Uint8Array(heaBuf),
  });
  triggerDownload(
    new Blob([zipped], { type: 'application/zip' }),
    `${sample.record_name}_${sample.ground_truth}_wfdb.zip`
  );
}

export async function downloadAllSamplesZip(samples) {
  const files = {};
  await Promise.all(
    samples.map(async (s) => {
      const [datRes, heaRes] = await Promise.all([fetch(s.dat_url), fetch(s.hea_url)]);
      const [datBuf, heaBuf] = await Promise.all([datRes.arrayBuffer(), heaRes.arrayBuffer()]);
      const folder = s.ground_truth.toLowerCase();
      files[`${folder}/${s.dat_filename}`] = new Uint8Array(datBuf);
      files[`${folder}/${s.hea_filename}`] = new Uint8Array(heaBuf);
    })
  );
  const zipped = zipSync(files);
  triggerDownload(new Blob([zipped], { type: 'application/zip' }), 'ptbxl_sample_ecg_files.zip');
}
