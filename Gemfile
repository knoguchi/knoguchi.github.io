# Local preview only (GitHub Pages builds the site itself):
#   bundle config set --local path vendor/bundle && bundle install && bundle exec jekyll serve
source "https://rubygems.org"

gem "jekyll", "~> 4.3"
gem "minima", "~> 2.5"

group :jekyll_plugins do
  gem "jekyll-feed"
  gem "jekyll-seo-tag"
end

# not bundled with Ruby 3.4+ / 4.x, but Jekyll still loads them
gem "webrick"
gem "csv"
gem "base64"
gem "bigdecimal"
gem "logger"
