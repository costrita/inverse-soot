// svgo settings for make plots-svg. Keeps the data-i18n / data-num keys and the viewBox; 2 decimals
// of a point are far below a pixel at the size the figures are shown. Ids get the figure's name as
// a prefix (chaos-error_growth__a), so several figures can be inlined in one page.
import { basename } from 'node:path';

export default {
  multipass: true,
  plugins: [
    {
      name: 'preset-default',
      params: {
        overrides: {
          cleanupNumericValues: { floatPrecision: 2 },
          convertPathData: { floatPrecision: 2 },
          convertTransform: { floatPrecision: 3 },
        },
      },
    },
    {
      name: 'prefixIds',
      params: { prefix: (_node, info) => basename(info.path ?? 'figure').replace(/\.(vector|raster)\.svg$/, '') },
    },
  ],
};
