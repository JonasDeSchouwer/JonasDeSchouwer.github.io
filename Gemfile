source "https://rubygems.org"

# The site is built by `.github/workflows/pages.yml`, not by the GitHub Pages
# default build. So we are not limited to the `github-pages` gem and its plugin
# whitelist. Run locally with `pixi run serve` (see `pixi.toml`).
gem "jekyll", "~> 4.4"

gem "jekyll-theme-hydejack", "~> 9.1"

# Renders math to HTML at build time (no math JavaScript in the browser).
# ExecJS needs a JavaScript runtime; duktape is embedded, so Node is not required.
gem "kramdown-math-katex"
gem "duktape"

# Fixes `jekyll serve` in ruby 3
gem "webrick"

group :jekyll_plugins do
  gem "jekyll-default-layout"
  gem "jekyll-feed"
  gem "jekyll-optional-front-matter"
  gem "jekyll-paginate"
  gem "jekyll-readme-index"
  gem "jekyll-redirect-from"
  gem "jekyll-relative-links"
  gem "jekyll-seo-tag"
  gem "jekyll-sitemap"
  gem "jekyll-titles-from-headings"
  gem "jekyll-include-cache"
  gem "jekyll-compose"
  gem "jekyll-scholar", "~> 7.1"   # BibTeX citations for blog posts
end

gem 'wdm', '>= 0.1.0' if Gem.win_platform?
gem "tzinfo-data" if Gem.win_platform?
gem "rake", ">= 12.3.3"
gem "kramdown", ">= 2.3.2"
gem 'nokogiri'                     # used by _plugins/article.rb
gem 'listen', '~> 3.2'
