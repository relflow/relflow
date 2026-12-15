import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { hostedURLs } from './src/lib/site/build.mjs';

const address = new URL(process.env.RELFLOW_DOCS_URL || 'https://www.relflow.ai/');
const revision = process.env.RELFLOW_DOCS_REVISION;
if (revision && !/^[a-f0-9]{40}$/.test(revision))
  throw new Error('RELFLOW_DOCS_REVISION must be the complete checkout Git revision.');

export default defineConfig({
  site: address.origin,
  base: address.pathname,
  output: 'static',
  trailingSlash: 'always',
  devToolbar: { enabled: false },
  integrations: [
    starlight({
      title: 'relflow',
      tableOfContents: false,
      description:
        'Build predictive neural models from typed Python schemas, nested records, and histories.',
      favicon: '/favicon.svg',
      logo: {
        light: './src/assets/branding/header.light.svg',
        dark: './src/assets/branding/header.dark.svg',
        replacesTitle: true,
        alt: '',
      },
      components: {
        PageFrame: './src/components/PageFrame.astro',
        Sidebar: './src/components/Sidebar.astro',
        EditLink: './src/components/SourceLink.astro',
      },
      head: [{ tag: 'meta', attrs: { name: 'readthedocs-addons-api-version', content: '1' } }],
      ...(revision
        ? {
            editLink: {
              baseUrl: `https://github.com/relflow/relflow/blob/${revision}/docs/starlight/`,
            },
          }
        : {}),
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/relflow/relflow' },
        { icon: 'discord', label: 'Discord', href: 'https://discord.gg/DVyZUkvTFA' },
        { icon: 'linkedin', label: 'LinkedIn', href: 'https://www.linkedin.com/company/relflow' },
      ],
      customCss: ['./src/styles/site.css', './src/styles/notes.css'],
      sidebar: [
        {
          label: 'Get started',
          items: [
            { label: 'What is relflow?', slug: '' },
            { label: 'Featureless modeling', slug: 'featureless' },
            { label: 'Modular modeling', slug: 'modular' },
            { label: 'Model scaling', slug: 'scaling' },
            { label: 'Installation', slug: 'installation' },
          ],
        },
        {
          label: 'Core concepts',
          items: [
            { label: 'Model trees', slug: 'concepts/models' },
            { label: 'Context branches', slug: 'concepts/branches' },
            { label: 'Leaf types', slug: 'concepts/data-types' },
            { label: 'Data flow', slug: 'concepts/data-flow' },
            { label: 'Targets & masking', slug: 'concepts/targets' },
            { label: 'Runtime', slug: 'concepts/runtime' },
          ],
        },
        {
          label: 'Leaf types',
          items: [
            {
              label: 'Continuous data',
              items: [
                { label: 'Number', slug: 'data-types/number' },
                { label: 'Quantile', slug: 'data-types/quantile' },
                { label: 'Vector', slug: 'data-types/vector' },
                { label: 'Coordinates', slug: 'data-types/coordinates' },
                { label: 'Ordinal', slug: 'data-types/ordinal' },
              ],
            },
            {
              label: 'Discrete data',
              items: [
                { label: 'Category', slug: 'data-types/category' },
                { label: 'Boolean', slug: 'data-types/boolean' },
                { label: 'Enum', slug: 'data-types/enum' },
                { label: 'Hash', slug: 'data-types/hash' },
                { label: 'Set', slug: 'data-types/set' },
                { label: 'Group', slug: 'data-types/group' },
              ],
            },
            {
              label: 'Calendar data',
              items: [
                { label: 'Period', slug: 'data-types/period' },
                { label: 'Duration', slug: 'data-types/duration' },
              ],
            },
            {
              label: 'Multimodal data',
              items: [
                { label: 'Text', slug: 'data-types/text' },
                { label: 'Image', slug: 'data-types/image' },
                { label: 'Audio', slug: 'data-types/audio' },
                { label: 'Video', slug: 'data-types/video' },
              ],
            },
            {
              label: 'Other data',
              items: [{ label: 'Custom leaf types', slug: 'advanced/custom-data-types' }],
            },
          ],
        },
        {
          label: 'Advanced usage',
          collapsed: true,
          items: [
            { label: 'Overview', slug: 'advanced' },
            {
              label: 'Data',
              items: [
                { label: 'Data modules', slug: 'advanced/data-modules' },
                { label: 'Hurdle', slug: 'advanced/hurdle' },
                { label: 'Distributed training & streaming', slug: 'advanced/distributed-data' },
              ],
            },
            {
              label: 'Modeling',
              items: [
                { label: 'Masking & pretraining', slug: 'advanced/masking-and-pretraining' },
                { label: 'Chronological branches', slug: 'advanced/chronological-branches' },
                { label: 'Regularization', slug: 'advanced/regularization' },
              ],
            },
            {
              label: 'Model state',
              items: [
                { label: 'Training & learned state', slug: 'advanced/training' },
                { label: 'Online vocabulary', slug: 'advanced/online-vocabulary' },
                { label: 'Checkpoints & model state', slug: 'advanced/checkpoints-and-state' },
                { label: 'Mutations', slug: 'advanced/mutations' },
              ],
            },
            {
              label: 'Production',
              items: [
                { label: 'Inference & deployment', slug: 'advanced/inference-and-deployment' },
                { label: 'Embeddings', slug: 'advanced/embeddings' },
                { label: 'Command line', slug: 'advanced/command-line' },
              ],
            },
            {
              label: 'Extensions',
              items: [
                { label: 'Custom data modules', slug: 'advanced/custom-data-modules' },
                // Also listed under Leaf types; its frontmatter sets prev/next for this position.
                { label: 'Custom leaf types', slug: 'advanced/custom-data-types' },
              ],
            },
          ],
        },
        { label: 'API map', slug: 'api-map' },
        { label: 'Benchmarks', slug: 'benchmarks' },
        { label: 'Evidence', slug: 'evidence' },
        { label: 'License', slug: 'license' },
      ],
      pagination: true,
      disable404Route: true,
      credits: false,
    }),
    hostedURLs(address.pathname),
  ],
});
