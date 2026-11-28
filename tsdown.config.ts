import type { UserConfig } from 'tsdown'

const PLUGIN_ID = '@civilization/dsh-intent-guard'

export default [
  {
    name: `${PLUGIN_ID}/node`,
    entry: ['src/index.ts'],
    outDir: 'lib',
    format: ['esm'],
    platform: 'node',
    target: 'es2022',
    fixedExtension: false,
    dts: true,
    clean: true,
  },
] satisfies UserConfig[]
