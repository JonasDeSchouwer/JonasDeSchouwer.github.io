// Vite plugin: in `astro dev`, recompile MDX posts when a .bib file they cite changes.
//
// A post's .bib file is not imported by the post, so Vite does not see it as a
// dependency. We watch every .bib file that remark-citations has loaded, and on
// change we invalidate all MDX modules and reload the page.

import path from 'node:path';
import { loadedBibFiles, bibHooks } from './bib.mjs';

export default function watchBib() {
  return {
    name: 'watch-bib',
    apply: 'serve',
    configureServer(server) {
      const watch = (file) => server.watcher.add(file);
      loadedBibFiles.forEach(watch);
      bibHooks.onLoad = watch;

      server.watcher.on('change', (file) => {
        if (!loadedBibFiles.has(path.resolve(file))) return;
        const envs = server.environments ? Object.values(server.environments) : [server];
        for (const env of envs) {
          const graph = env.moduleGraph;
          if (!graph?.idToModuleMap) continue;
          for (const mod of graph.idToModuleMap.values()) {
            if (mod.id && /\.mdx(\?|$)/.test(mod.id)) graph.invalidateModule(mod);
          }
        }
        server.config.logger.info(`[watch-bib] ${path.basename(file)} changed, reloading posts`, { timestamp: true });
        (server.hot ?? server.ws).send({ type: 'full-reload' });
      });
    },
  };
}
